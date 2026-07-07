from __future__ import annotations

from collections import Counter
import hashlib
import itertools
import pickle
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import networkx as nx

from config import (
    MAX_RETRIEVED_PATHS_PER_META_PATH,
    MAX_WEBSITES_PER_OWNER_PER_META_PATH,
    META_PATH_TO_LABEL,
    SIMHASH_HAMMING_THRESHOLD,
    VISIBLE_OWNER_QUOTA_PER_META_PATH,
)


@dataclass(frozen=True)
class PathSegment:  # 表示推理路径中的一个关联证据，包含元路径类型、涉及的节点和关系、描述信息，以及可选的IP地址信息
    meta_path: str  # 元路径类型，例如m1、m2、m3、m4
    relation_path: Tuple[str, ...]  # 关系路径，例如("has_domain", "has_domain")表示两个网站通过相同的域名关联
    node_path: Tuple[str, ...]  # 节点路径，例如(website1_id, domain_id, website2_id)
    description: str   # 对该关联证据的自然语言描述
    ip1: Optional[str] = None # 可选的IP地址信息，主要用于m3类型的关联证据，表示两个网站的IP地址，以便后续计算IP距离等信息
    ip2: Optional[str] = None


@dataclass(frozen=True)
class RetrievedPath: # 表示从起始网站到目标网站的一条推理路径，包含多个PathSegment，每个PathSegment代表一个关联证据
    start_website_id: str # 起始网站ID
    end_website_id: str   # 目标网站ID
    website_hops: Tuple[str, ...] # 网站跳转路径，例如(website1_id, website2_id)表示直接关联，(website1_id, websiteX_id, website2_id)表示通过一个中间网站关联
    segments: Tuple[PathSegment, ...]  # 推理路径中的关联证据列表
    html_text: Optional[str] = None  #  目标网站的HTML文本内容
    owner_name: Optional[str] = None  # 目标网站的所有者名称
    owner_tags: Tuple[str, ...] = () # 目标网站的所有者标签，例如("hosting_provider", "malicious_actor")等，用于提供更多背景信息以辅助推理和决策

    @property
    def description(self) -> str: # 将路径中的所有关联证据的描述信息连接起来，形成对整个推理路径的自然语言描述，便于后续展示和解释
        return " then ".join(segment.description for segment in self.segments)

    def extend(self, suffix: "RetrievedPath") -> Optional["RetrievedPath"]:
        #   将当前路径与另一个路径进行连接，前提是当前路径的终点与另一个路径的起点相同。连接后形成一条更长的推理路径，包含更多的关联证据和跳转信息。如果连接后的路径中存在重复的网站跳转（即环路），则返回None表示无法连接。
        if self.end_website_id != suffix.start_website_id:
            raise ValueError("The suffix path must start from the current endpoint.")

        if self.segments and suffix.segments:
            last_segment = self.segments[-1]
            next_segment = suffix.segments[0]
            if (
                last_segment.meta_path == next_segment.meta_path
                and last_segment.description == next_segment.description
            ):
                return None

        combined_hops = self.website_hops + suffix.website_hops[1:]
        if len(set(combined_hops)) != len(combined_hops):
            return None

        return RetrievedPath( 
            start_website_id=self.start_website_id,
            end_website_id=suffix.end_website_id,
            website_hops=combined_hops,
            segments=self.segments + suffix.segments,
            html_text=suffix.html_text,
            owner_name=suffix.owner_name,
            owner_tags=suffix.owner_tags,
        )


class MetaRAGGraph: # 代表整个知识图谱，使用networkx库的有向图（DiGraph）来存储节点和边。提供了添加网站、添加关联证据、检索路径等功能。
    def __init__(self) -> None: 
        self.graph = nx.DiGraph()

    def get_graph_stats(self) -> Dict[str, object]:
        node_type_counts = Counter(
            str(attrs.get("type") or "Unknown")
            for _, attrs in self.graph.nodes(data=True)
        )
        relation_counts = Counter(
            str(attrs.get("relation") or "unknown")
            for _, _, attrs in self.graph.edges(data=True)
        )
        try:
            serialized_size_bytes = len(
                pickle.dumps(self.graph, protocol=pickle.HIGHEST_PROTOCOL)
            )
        except Exception:
            serialized_size_bytes = None

        return {
            "node_count": self.graph.number_of_nodes(),
            "edge_count": self.graph.number_of_edges(),
            "node_type_counts": dict(sorted(node_type_counts.items())),
            "relation_counts": dict(sorted(relation_counts.items())),
            "serialized_size_bytes": serialized_size_bytes,
        }

    def list_website_ids(self) -> List[str]:  # 列出图谱中所有类型为"Website"的节点ID，便于后续进行路径检索和关联分析
        return [
            node_id
            for node_id, attrs in self.graph.nodes(data=True)
            if attrs.get("type") == "Website"
        ]

    def add_owner(  # 添加一个所有者节点到图谱中，包含所有者ID、名称、标签和描述等属性信息。所有者节点用于表示网站的归属关系，便于后续分析和推理。
        self,
        owner_id: str,
        name: str,
        tags: Optional[Iterable[str]] = None,
        description: Optional[str] = None,
    ) -> str:
        self.graph.add_node(
            owner_id,
            type="Owner",
            name=name,
            tags=tuple(tags or ()),
            description=description,
        )
        return owner_id

    def add_website( # 添加一个网站节点到图谱中，并根据提供的信息添加相关的属性和关联边。包括URL、HTML文本、域名、IP地址、C块信息、地理位置以及所有者信息等。通过这些属性和边，构建起网站与其他实体之间的关联关系，为后续的路径检索和推理提供基础。 
        self,
        w_id: str,
        url: str,
        html_text: Optional[str] = None,
        domain: Optional[str] = None,
        ip: Optional[str] = None,
        asn: Optional[str] = None,
        bgp_prefix: Optional[str] = None,
        c_block: Optional[str] = None,
        city: Optional[str] = None,
        country: Optional[str] = None,
        owner_id: Optional[str] = None,
        owner_name: Optional[str] = None,
        owner_tags: Optional[Iterable[str]] = None,
        input_id: Optional[str] = None,
    ) -> str:
        self.graph.add_node(
            w_id,
            type="Website",
            url=url,
            asn=asn,
            bgp_prefix=bgp_prefix,
            input_id=input_id or w_id,
        )

        domain_id = None
        if html_text:
            html_id = f"html::{w_id}"
            self.graph.add_node(html_id, type="HTMLText", content=html_text)
            self.graph.add_edge(w_id, html_id, relation="has_html")

        if domain:
            domain_id = f"domain::{domain}"
            self.graph.add_node(domain_id, type="DomainName", content=domain)
            self.graph.add_edge(w_id, domain_id, relation="has_domain")

        if ip:
            ip_id = f"ip::{ip}"
            self.graph.add_node(
                ip_id,
                type="IPAddress",
                content=ip,
                asn=asn,
                bgp_prefix=bgp_prefix,
            )
            self.graph.add_edge(w_id, ip_id, relation="has_ip")

            if domain_id:
                self.graph.add_edge(domain_id, ip_id, relation="resolves_to")

            if bgp_prefix:
                prefix_id = f"prefix::{bgp_prefix}"
                self.graph.add_node(prefix_id, type="BGPPrefix", content=bgp_prefix)
                self.graph.add_edge(ip_id, prefix_id, relation="prefix_is")

            if asn:
                asn_id = f"asn::{asn}"
                self.graph.add_node(asn_id, type="ASN", content=asn)
                self.graph.add_edge(ip_id, asn_id, relation="announced_by_asn")

            c_block_value = c_block or self.extract_c_block(ip)
            if c_block_value:
                c_block_id = f"cblock::{c_block_value}"
                self.graph.add_node(c_block_id, type="IPCBlock", content=c_block_value)
                self.graph.add_edge(ip_id, c_block_id, relation="block_is")

            if city or country:
                location_key = self._build_location_key(city=city, country=country)
                location_id = f"loc::{location_key}"
                self.graph.add_node(
                    location_id,
                    type="Location",
                    city=city,
                    country=country,
                    content=location_key,
                )
                self.graph.add_edge(ip_id, location_id, relation="located_in")

        if owner_id or owner_name:
            resolved_owner_id = owner_id or self._owner_id_from_name(owner_name or "")
            if not self.graph.has_node(resolved_owner_id):
                self.add_owner(
                    owner_id=resolved_owner_id,
                    name=owner_name or resolved_owner_id,
                    tags=owner_tags,
                )
            elif owner_tags:
                existing_tags = tuple(self.graph.nodes[resolved_owner_id].get("tags", ()))
                merged_tags = tuple(dict.fromkeys(existing_tags + tuple(owner_tags)))
                self.graph.nodes[resolved_owner_id]["tags"] = merged_tags
            self.graph.add_edge(w_id, resolved_owner_id, relation="belongs_to")

        return w_id

    def add_html_similarity(self, website_id_1: str, website_id_2: str) -> None:
        # 添加两个网站之间的HTML相似性关联边。首先获取两个网站对应的HTML文本节点，如果任一网站没有HTML文本，则无法添加相似性边。
        html_1 = self.get_linked_entity(website_id_1, "has_html")
        html_2 = self.get_linked_entity(website_id_2, "has_html")
        if not html_1 or not html_2:
            return

        self.graph.add_edge(html_1, html_2, relation="is_similar_to")
        self.graph.add_edge(html_2, html_1, relation="is_similar_to")

    def build_html_similarity_edges( # 遍历图谱中所有网站节点，计算它们的HTML文本的SimHash值，并根据SimHash值之间的汉明距离来判断是否添加HTML相似性边。只有当两个网站的HTML文本SimHash值之间的汉明距离小于等于指定阈值时，才认为它们具有相似的网页内容，从而在图谱中添加相互指向的"is_similar_to"边。
        self,
        threshold: int = SIMHASH_HAMMING_THRESHOLD,
    ) -> None:
        html_records = []
        for website_id in self.list_website_ids():
            html_id = self.get_linked_entity(website_id, "has_html")
            html_text = self.get_node_attr(html_id, "content")
            if not html_id or not self._is_valid_html_text(html_text):
                continue
            html_records.append(
                (website_id, html_id, html_text, self._compute_simhash(html_text))
            )

        for left_record, right_record in itertools.combinations(html_records, 2):
            _, left_html_id, _, left_hash = left_record
            _, right_html_id, _, right_hash = right_record
            if self._hamming_distance(left_hash, right_hash) <= threshold:
                self.graph.add_edge(left_html_id, right_html_id, relation="is_similar_to")
                self.graph.add_edge(right_html_id, left_html_id, relation="is_similar_to")

    def retrieve_paths(self, start_id: str, meta_path_type: str) -> List[RetrievedPath]:
        if not self.graph.has_node(start_id):
            return []

        if meta_path_type == "m1":
            return self._retrieve_same_domain_paths(start_id)
        if meta_path_type == "m2":
            return self._retrieve_similar_html_paths(start_id)
        if meta_path_type == "m3":
            return self._retrieve_same_cblock_paths(start_id)
        if meta_path_type == "m4":
            return self._retrieve_same_location_paths(start_id)
        if meta_path_type == "m5":
            return self._retrieve_same_bgp_prefix_paths(start_id)
        if meta_path_type == "m6":
            return self._retrieve_same_asn_paths(start_id)
        return []

    def get_website_info(self, website_id: str) -> Dict[str, object]:
        if not self.graph.has_node(website_id):
            return {}

        html_id = self.get_linked_entity(website_id, "has_html")
        domain_id = self.get_linked_entity(website_id, "has_domain")
        ip_id = self.get_linked_entity(website_id, "has_ip")
        owner_id = self.get_linked_entity(website_id, "belongs_to")

        c_block_id = self.get_linked_entity(ip_id, "block_is") if ip_id else None
        location_id = self.get_linked_entity(ip_id, "located_in") if ip_id else None

        owner_tags = ()
        owner_name = None
        if owner_id:
            owner_name = self.graph.nodes[owner_id].get("name")
            owner_tags = tuple(self.graph.nodes[owner_id].get("tags", ()))

        return {
            "id": website_id,
            "input_id": self.graph.nodes[website_id].get("input_id") or website_id,
            "url": self.graph.nodes[website_id].get("url"),
            "html": self.get_node_attr(html_id, "content"),
            "domain": self.get_node_attr(domain_id, "content"),
            "ip": self.get_node_attr(ip_id, "content"),
            "asn": self.graph.nodes[website_id].get("asn") or self.get_node_attr(ip_id, "asn"),
            "bgp_prefix": self.graph.nodes[website_id].get("bgp_prefix")
            or self.get_node_attr(ip_id, "bgp_prefix"),
            "c_block": self.get_node_attr(c_block_id, "content"),
            "city": self.get_node_attr(location_id, "city"),
            "country": self.get_node_attr(location_id, "country"),
            "owner_name": owner_name,
            "owner_tags": owner_tags,
        }

    def get_node_attr(self, node_id: Optional[str], attr: str) -> Optional[object]:
        if not node_id or not self.graph.has_node(node_id):
            return None
        return self.graph.nodes[node_id].get(attr)

    def get_linked_entity(self, node_id: Optional[str], relation: str) -> Optional[str]:
        if not node_id or not self.graph.has_node(node_id):
            return None

        for neighbor in self.graph.successors(node_id):
            edge = self.graph.edges[node_id, neighbor]
            if edge.get("relation") == relation:
                return neighbor
        return None

    def get_backward_linked_entities(self, node_id: Optional[str], relation: str) -> List[str]:
        if not node_id or not self.graph.has_node(node_id):
            return []

        results = []
        for predecessor in self.graph.predecessors(node_id):
            edge = self.graph.edges[predecessor, node_id]
            if edge.get("relation") == relation:
                results.append(predecessor)
        return results

    @staticmethod
    def extract_c_block(ip: Optional[str]) -> Optional[str]:
        if not ip:
            return None
        octets = ip.split(".")
        if len(octets) != 4:
            return None
        return ".".join(octets[:3])

    @staticmethod
    def _build_location_key(city: Optional[str], country: Optional[str]) -> str:
        parts = [part for part in (city, country) if part]
        return ", ".join(parts) if parts else "unknown"

    @staticmethod
    def _owner_id_from_name(owner_name: str) -> str:
        normalized = owner_name.strip()
        if not normalized:
            return "owner::unknown"

        digest = hashlib.sha1(normalized.casefold().encode("utf-8")).hexdigest()[:16]
        ascii_hint = re.sub(r"[^a-zA-Z0-9]+", "_", normalized).strip("_").lower()
        if ascii_hint:
            ascii_hint = ascii_hint[:48]
            return f"owner::{ascii_hint}::{digest}"
        return f"owner::u::{digest}"

    def _retrieve_same_domain_paths(self, start_id: str) -> List[RetrievedPath]:
        domain_id = self.get_linked_entity(start_id, "has_domain")
        if not domain_id:
            return []

        domain = self.get_node_attr(domain_id, "content")
        candidate_ids = []
        for other_website_id in self.get_backward_linked_entities(domain_id, "has_domain"):
            if other_website_id == start_id:
                continue
            candidate_ids.append(other_website_id)

        selected_website_ids = self._select_candidate_website_ids(
            start_id=start_id,
            meta_path="m1",
            website_ids=candidate_ids,
        )
        candidates = []
        for other_website_id in selected_website_ids:
            candidates.append(
                self._build_single_segment_path(
                    start_id=start_id,
                    end_id=other_website_id,
                    meta_path="m1",
                    node_path=(start_id, domain_id, other_website_id),
                    relation_path=("has_domain", "has_domain"),
                    description=f"{META_PATH_TO_LABEL['m1']}: {domain}",
                )
            )
        return self._deduplicate_paths(candidates)

    def _retrieve_similar_html_paths(self, start_id: str) -> List[RetrievedPath]:
        # 首先获取起始网站对应的HTML文本节点，如果没有HTML文本，则无法检索基于HTML相似性的路径。然后通过该HTML文本节点找到所有相似的HTML文本节点，最后通过这些相似的HTML文本节点找到对应的网站节点，构建出从起始网站到这些相似网站的推理路径，并返回这些路径的列表。
        html_id = self.get_linked_entity(start_id, "has_html")
        if not html_id:
            return []

        candidates = []
        for similar_html_id in self._outgoing_neighbors(html_id, "is_similar_to"):
            for other_website_id in self.get_backward_linked_entities(similar_html_id, "has_html"):
                if other_website_id == start_id:
                    continue
                candidates.append(
                    self._build_single_segment_path(
                        start_id=start_id,
                        end_id=other_website_id,
                        meta_path="m2",
                        node_path=(start_id, html_id, similar_html_id, other_website_id),
                        relation_path=("has_html", "is_similar_to", "has_html"),
                        description=META_PATH_TO_LABEL["m2"],
                    )
                )
        return self._deduplicate_paths(candidates)

    def _retrieve_same_cblock_paths(self, start_id: str) -> List[RetrievedPath]:
        ip_id = self.get_linked_entity(start_id, "has_ip")
        c_block_id = self.get_linked_entity(ip_id, "block_is") if ip_id else None
        if not ip_id or not c_block_id:
            return []

        ip_1 = self.get_node_attr(ip_id, "content")
        c_block = self.get_node_attr(c_block_id, "content")
        candidate_ids = []
        ip_lookup: Dict[str, str] = {}
        for other_ip_id in self.get_backward_linked_entities(c_block_id, "block_is"):
            if other_ip_id == ip_id:
                continue
            ip_lookup[other_ip_id] = self.get_node_attr(other_ip_id, "content")
            for other_website_id in self.get_backward_linked_entities(other_ip_id, "has_ip"):
                if other_website_id == start_id:
                    continue
                candidate_ids.append(other_website_id)

        selected_website_ids = self._select_candidate_website_ids(
            start_id=start_id,
            meta_path="m3",
            website_ids=candidate_ids,
        )
        candidates = []
        for other_website_id in selected_website_ids:
            other_ip_id = self.get_linked_entity(other_website_id, "has_ip")
            ip_2 = ip_lookup.get(other_ip_id) or self.get_node_attr(other_ip_id, "content")
            if not other_ip_id:
                continue
            candidates.append(
                self._build_single_segment_path(
                    start_id=start_id,
                    end_id=other_website_id,
                    meta_path="m3",
                    node_path=(start_id, ip_id, c_block_id, other_ip_id, other_website_id),
                    relation_path=("has_ip", "block_is", "block_is", "has_ip"),
                    description=f"{META_PATH_TO_LABEL['m3']}: {c_block}",
                    ip1=ip_1,
                    ip2=ip_2,
                )
            )
        return self._deduplicate_paths(candidates)

    def _retrieve_same_location_paths(self, start_id: str) -> List[RetrievedPath]:
        ip_id = self.get_linked_entity(start_id, "has_ip")
        location_id = self.get_linked_entity(ip_id, "located_in") if ip_id else None
        if not ip_id or not location_id:
            return []

        location_label = self.get_node_attr(location_id, "content")
        candidate_ids = []
        for other_ip_id in self.get_backward_linked_entities(location_id, "located_in"):
            if other_ip_id == ip_id:
                continue
            for other_website_id in self.get_backward_linked_entities(other_ip_id, "has_ip"):
                if other_website_id == start_id:
                    continue
                candidate_ids.append(other_website_id)

        selected_website_ids = self._select_candidate_website_ids(
            start_id=start_id,
            meta_path="m4",
            website_ids=candidate_ids,
        )
        candidates = []
        for other_website_id in selected_website_ids:
            other_ip_id = self.get_linked_entity(other_website_id, "has_ip")
            if not other_ip_id:
                continue
            candidates.append(
                self._build_single_segment_path(
                    start_id=start_id,
                    end_id=other_website_id,
                    meta_path="m4",
                    node_path=(start_id, ip_id, location_id, other_ip_id, other_website_id),
                    relation_path=("has_ip", "located_in", "located_in", "has_ip"),
                    description=f"{META_PATH_TO_LABEL['m4']}: {location_label}",
                )
            )
        return self._deduplicate_paths(candidates)

    def _retrieve_same_bgp_prefix_paths(self, start_id: str) -> List[RetrievedPath]:
        ip_id = self.get_linked_entity(start_id, "has_ip")
        prefix_id = self.get_linked_entity(ip_id, "prefix_is") if ip_id else None
        if not ip_id or not prefix_id:
            return []

        prefix_label = self.get_node_attr(prefix_id, "content")
        candidate_ids = []
        for other_ip_id in self.get_backward_linked_entities(prefix_id, "prefix_is"):
            if other_ip_id == ip_id:
                continue
            for other_website_id in self.get_backward_linked_entities(other_ip_id, "has_ip"):
                if other_website_id == start_id:
                    continue
                candidate_ids.append(other_website_id)

        selected_website_ids = self._select_candidate_website_ids(
            start_id=start_id,
            meta_path="m5",
            website_ids=candidate_ids,
        )
        candidates = []
        for other_website_id in selected_website_ids:
            other_ip_id = self.get_linked_entity(other_website_id, "has_ip")
            if not other_ip_id:
                continue
            candidates.append(
                self._build_single_segment_path(
                    start_id=start_id,
                    end_id=other_website_id,
                    meta_path="m5",
                    node_path=(start_id, ip_id, prefix_id, other_ip_id, other_website_id),
                    relation_path=("has_ip", "prefix_is", "prefix_is", "has_ip"),
                    description=f"{META_PATH_TO_LABEL['m5']}: {prefix_label}",
                )
            )
        return self._deduplicate_paths(candidates)

    def _retrieve_same_asn_paths(self, start_id: str) -> List[RetrievedPath]:
        ip_id = self.get_linked_entity(start_id, "has_ip")
        asn_id = self.get_linked_entity(ip_id, "announced_by_asn") if ip_id else None
        if not ip_id or not asn_id:
            return []

        asn_label = self.get_node_attr(asn_id, "content")
        candidate_ids = []
        for other_ip_id in self.get_backward_linked_entities(asn_id, "announced_by_asn"):
            if other_ip_id == ip_id:
                continue
            for other_website_id in self.get_backward_linked_entities(other_ip_id, "has_ip"):
                if other_website_id == start_id:
                    continue
                candidate_ids.append(other_website_id)

        selected_website_ids = self._select_candidate_website_ids(
            start_id=start_id,
            meta_path="m6",
            website_ids=candidate_ids,
        )
        candidates = []
        for other_website_id in selected_website_ids:
            other_ip_id = self.get_linked_entity(other_website_id, "has_ip")
            if not other_ip_id:
                continue
            candidates.append(
                self._build_single_segment_path(
                    start_id=start_id,
                    end_id=other_website_id,
                    meta_path="m6",
                    node_path=(start_id, ip_id, asn_id, other_ip_id, other_website_id),
                    relation_path=("has_ip", "announced_by_asn", "announced_by_asn", "has_ip"),
                    description=f"{META_PATH_TO_LABEL['m6']}: {asn_label}",
                )
            )
        return self._deduplicate_paths(candidates)

    def _build_single_segment_path( # 构建一条包含单个关联证据的推理路径。
        self,
        start_id: str,
        end_id: str,
        meta_path: str,
        node_path: Tuple[str, ...],
        relation_path: Tuple[str, ...],
        description: str,
        ip1: Optional[str] = None,
        ip2: Optional[str] = None,
    ) -> RetrievedPath:
        end_info = self.get_website_info(end_id)
        segment = PathSegment(
            meta_path=meta_path,
            relation_path=relation_path,
            node_path=node_path,
            description=description,
            ip1=ip1,
            ip2=ip2,
        )
        return RetrievedPath(
            start_website_id=start_id,
            end_website_id=end_id,
            website_hops=(start_id, end_id),
            segments=(segment,),
            html_text=end_info.get("html"),
            owner_name=end_info.get("owner_name"),
            owner_tags=tuple(end_info.get("owner_tags") or ()),
        )

    def _outgoing_neighbors(self, node_id: str, relation: str) -> List[str]:
        neighbors = []
        for neighbor in self.graph.successors(node_id):
            if self.graph.edges[node_id, neighbor].get("relation") == relation:
                neighbors.append(neighbor)
        return neighbors

    def _select_candidate_website_ids(
        self,
        start_id: str,
        meta_path: str,
        website_ids: Iterable[str],
    ) -> List[str]:
        unique_website_ids = list(dict.fromkeys(website_ids))
        max_candidates = int(MAX_RETRIEVED_PATHS_PER_META_PATH.get(meta_path, len(unique_website_ids)))
        if len(unique_website_ids) <= max_candidates:
            return unique_website_ids

        start_info = self.get_website_info(start_id)
        visible_quota = min(
            int(VISIBLE_OWNER_QUOTA_PER_META_PATH.get(meta_path, max_candidates)),
            max_candidates,
        )
        per_owner_cap = max(1, int(MAX_WEBSITES_PER_OWNER_PER_META_PATH.get(meta_path, max_candidates)))

        visible_candidates = []
        hidden_candidates = []
        for website_id in unique_website_ids:
            profile = self.get_website_info(website_id)
            entry = (
                self._candidate_priority(
                    start_info=start_info,
                    end_info=profile,
                    meta_path=meta_path,
                ),
                website_id,
                profile,
            )
            if profile.get("owner_name"):
                visible_candidates.append(entry)
            else:
                hidden_candidates.append(entry)

        visible_candidates.sort(key=lambda item: item[0], reverse=True)
        hidden_candidates.sort(key=lambda item: item[0], reverse=True)

        selected_ids: List[str] = []
        owner_usage: Counter = Counter()

        def maybe_take(entries, limit: int) -> None:
            for _, website_id, profile in entries:
                if len(selected_ids) >= limit:
                    break
                owner_name = str(profile.get("owner_name") or "").strip()
                owner_key = owner_name or f"__hidden__::{website_id}"
                if owner_usage[owner_key] >= per_owner_cap:
                    continue
                owner_usage[owner_key] += 1
                selected_ids.append(website_id)

        maybe_take(visible_candidates, visible_quota)
        maybe_take(hidden_candidates, max_candidates)
        maybe_take(visible_candidates, max_candidates)

        if len(selected_ids) < max_candidates:
            seen = set(selected_ids)
            for website_id in unique_website_ids:
                if website_id in seen:
                    continue
                selected_ids.append(website_id)
                seen.add(website_id)
                if len(selected_ids) >= max_candidates:
                    break

        return selected_ids[:max_candidates]

    @staticmethod
    def _candidate_priority(
        start_info: Dict[str, object],
        end_info: Dict[str, object],
        meta_path: str,
    ) -> Tuple[float, int, int, int, int, str]:
        start_domain = str(start_info.get("domain") or "")
        start_asn = str(start_info.get("asn") or "")
        start_prefix = str(start_info.get("bgp_prefix") or "")
        start_c_block = str(start_info.get("c_block") or "")
        start_city = str(start_info.get("city") or "")
        start_ip = str(start_info.get("ip") or "")

        end_domain = str(end_info.get("domain") or "")
        end_asn = str(end_info.get("asn") or "")
        end_prefix = str(end_info.get("bgp_prefix") or "")
        end_c_block = str(end_info.get("c_block") or "")
        end_city = str(end_info.get("city") or "")
        end_ip = str(end_info.get("ip") or "")
        end_owner = str(end_info.get("owner_name") or "")

        visible_owner = 1 if end_owner else 0
        same_domain = 1 if start_domain and start_domain == end_domain else 0
        same_asn = 1 if start_asn and start_asn == end_asn else 0
        same_prefix = 1 if start_prefix and start_prefix == end_prefix else 0
        same_c_block = 1 if start_c_block and start_c_block == end_c_block else 0
        same_city = 1 if start_city and start_city == end_city else 0
        ip_distance_bonus = MetaRAGGraph._ip_distance_bonus(start_ip, end_ip)

        if meta_path == "m1":
            return (
                float(visible_owner),
                same_prefix,
                same_asn,
                same_c_block,
                same_city,
                end_info.get("id") or "",
            )
        if meta_path == "m5":
            return (
                float(visible_owner),
                same_domain,
                same_c_block,
                same_asn,
                same_city,
                end_info.get("id") or "",
            )
        if meta_path == "m6":
            return (
                float(visible_owner),
                same_prefix,
                same_c_block,
                same_domain,
                same_city,
                end_info.get("id") or "",
            )
        if meta_path == "m3":
            return (
                float(visible_owner),
                same_domain,
                same_prefix,
                same_asn,
                int(ip_distance_bonus * 1_000_000),
                end_info.get("id") or "",
            )
        if meta_path == "m4":
            return (
                float(visible_owner),
                same_domain,
                same_prefix,
                same_asn,
                same_c_block,
                end_info.get("id") or "",
            )
        return (
            float(visible_owner),
            same_domain,
            same_prefix,
            same_asn,
            same_c_block,
            end_info.get("id") or "",
        )

    @staticmethod
    def _ip_distance_bonus(ip1: str, ip2: str) -> float:
        try:
            left = tuple(int(part) for part in ip1.split("."))
            right = tuple(int(part) for part in ip2.split("."))
            if len(left) != 4 or len(right) != 4:
                return 0.0
            distance = sum(abs(a - b) for a, b in zip(left, right))
            return 1.0 / (1.0 + float(distance))
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _deduplicate_paths(paths: Iterable[RetrievedPath]) -> List[RetrievedPath]:
        return sorted(set(paths), key=lambda path: (path.end_website_id, path.description))

    @staticmethod
    def _compute_simhash(text: str, bits: int = 64) -> int:
        token_weights: Dict[str, int] = {}
        for token in re.findall(r"[a-zA-Z0-9_]+", text.lower()):
            token_weights[token] = token_weights.get(token, 0) + 1

        bit_vector = [0] * bits
        for token, weight in token_weights.items():
            token_hash = int.from_bytes(
                hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(),
                byteorder="big",
            )
            for index in range(bits):
                if token_hash & (1 << index):
                    bit_vector[index] += weight
                else:
                    bit_vector[index] -= weight

        fingerprint = 0
        for index, value in enumerate(bit_vector):
            if value >= 0:
                fingerprint |= 1 << index
        return fingerprint

    @staticmethod
    def _hamming_distance(left_hash: int, right_hash: int) -> int:
        return (left_hash ^ right_hash).bit_count()

    @staticmethod
    def _is_valid_html_text(text: Optional[str]) -> bool:
        if not text:
            return False

        normalized = re.sub(r"\s+", " ", text).strip().lower()
        if len(normalized) < 15:
            return False

        invalid_markers = (
            "404",
            "403",
            "not found",
            "forbidden",
            "access denied",
            "page not found",
        )
        if any(marker in normalized for marker in invalid_markers):
            return False

        tokens = re.findall(r"[a-zA-Z0-9_]+", normalized)
        return len(tokens) >= 3
