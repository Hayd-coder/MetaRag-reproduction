from __future__ import annotations

from collections import Counter
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Iterable, Optional

try:
    import requests
except ImportError:  # pragma: no cover - urllib fallback keeps the prototype runnable.
    requests = None

from config import (
    DEFAULT_LLM_MAX_RETRIES,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_LLM_RETRY_BACKOFF_SECONDS,
    DEFAULT_LLM_TEMPERATURE,
    DEFAULT_LLM_TIMEOUT_SECONDS,
    PROVIDER_API_KEY_ENV_VARS,
    PROVIDER_DEFAULT_BASE_URLS,
    PROVIDER_DEFAULT_MODELS,
)


class _HTTPErrorBody:
    def __init__(self, text: str):
        self._body = str(text or "").encode("utf-8", errors="replace")

    def read(self) -> bytes:
        return self._body

    def close(self) -> None:
        return None


class MetaRAG_LLM:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        provider: str = DEFAULT_LLM_PROVIDER,
        base_url: Optional[str] = None,
        response_fn=None,
        mock_responses=None,
        temperature: float = DEFAULT_LLM_TEMPERATURE,
        timeout_seconds: int = DEFAULT_LLM_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_LLM_MAX_RETRIES,
        retry_backoff_seconds: float = DEFAULT_LLM_RETRY_BACKOFF_SECONDS,
    ):
        self.provider = provider
        self.api_key = api_key
        self.model_name = model_name or PROVIDER_DEFAULT_MODELS.get(provider)
        self.base_url = base_url or PROVIDER_DEFAULT_BASE_URLS.get(provider)
        self.response_fn = response_fn
        self.mock_responses = list(mock_responses or [])
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(1, int(max_retries))
        self.retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        self.call_history = []

    def generate(self, prompt: str, purpose: str = "generic") -> str:
        started_at = time.perf_counter()
        usage = None
        usage_source = "none"

        if self.response_fn is not None:
            response_text = self.response_fn(prompt)
        elif self.mock_responses:
            response_text = self.mock_responses.pop(0)
        elif self.provider in {"deepseek", "openai"}:
            result = self._generate_openai_compatible(prompt, purpose=purpose)
            response_text = result["text"]
            usage = result.get("usage")
            usage_source = result.get("usage_source", "none")
        elif self.provider == "gemini":
            result = self._generate_gemini(prompt, purpose=purpose)
            response_text = result["text"]
            usage = result.get("usage")
            usage_source = result.get("usage_source", "none")
        else:
            raise RuntimeError(f"Unsupported LLM provider: {self.provider}")

        elapsed_seconds = time.perf_counter() - started_at
        self.call_history.append(
            {
                "purpose": purpose,
                "provider": self.provider,
                "model_name": self.model_name,
                "elapsed_seconds": elapsed_seconds,
                "prompt_char_count": len(prompt or ""),
                "completion_char_count": len(response_text or ""),
                "prompt_tokens": self._safe_int(usage.get("prompt_tokens")) if usage else None,
                "completion_tokens": self._safe_int(usage.get("completion_tokens")) if usage else None,
                "total_tokens": self._safe_int(usage.get("total_tokens")) if usage else None,
                "usage_source": usage_source,
            }
        )
        return response_text

    def get_metrics_cursor(self) -> int:
        return len(self.call_history)

    def collect_metrics_since(self, cursor: int) -> Dict[str, Any]:
        calls = self.call_history[max(0, int(cursor)) :]
        purpose_counter = Counter(str(call.get("purpose") or "generic") for call in calls)
        token_tracked_calls = [
            call for call in calls if call.get("total_tokens") is not None
        ]
        total_prompt_tokens = (
            sum(int(call["prompt_tokens"] or 0) for call in token_tracked_calls)
            if token_tracked_calls
            else None
        )
        total_completion_tokens = (
            sum(int(call["completion_tokens"] or 0) for call in token_tracked_calls)
            if token_tracked_calls
            else None
        )
        total_tokens = (
            sum(int(call["total_tokens"] or 0) for call in token_tracked_calls)
            if token_tracked_calls
            else None
        )
        total_elapsed_seconds = sum(float(call.get("elapsed_seconds") or 0.0) for call in calls)
        return {
            "call_count": len(calls),
            "purpose_counts": dict(sorted(purpose_counter.items())),
            "total_elapsed_seconds": total_elapsed_seconds,
            "average_elapsed_seconds": (
                total_elapsed_seconds / len(calls) if calls else 0.0
            ),
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_tokens,
            "token_tracked_call_count": len(token_tracked_calls),
            "calls": calls,
        }

    def build_dynamic_retrieval_prompt(
        self,
        target_info,
        related_websites_info="None",
        allowed_path_labels=None,
        query_context_mode="full",
    ):
        query_record_id = target_info.get("input_id") or target_info["id"]
        if allowed_path_labels:
            allowed_path_text = ", ".join(f"\"{label}\"" for label in allowed_path_labels)
        else:
            allowed_path_text = (
                "\"similar webpage content\", \"same primary domain\", "
                "\"same IP C-block\", \"same BGP prefix\", \"same ASN\", "
                "\"same IP-geolocated city\""
            )
        if query_context_mode == "input-only":
            query_data_rule = (
                "The provided information includes the query record identifier and any "
                "retrieved related records. The query record's own locator, webpage text, "
                "domain name, IP address, ASN, BGP prefix, IP C-block, and city are not "
                "provided as direct evidence in this mode."
            )
            query_input_text = (
                f"Now, you are given only the query asset identifier: {query_record_id}.\n"
                "Treat this identifier only as the lookup key used to request graph paths. "
                "Do not infer the owner from the identifier itself, and do not assume hidden "
                "query fields such as locator, webpage text, domain name, IP address, ASN, "
                "BGP prefix, IP C-block, or city unless they appear in retrieved related records."
            )
        elif query_context_mode == "paper-ip-key":
            query_data_rule = (
                "The provided information follows the paper setting: the query record's owner "
                "is hidden, while its observable website information is provided. The query "
                "identifier is an IP address used only as the lookup key and start node for "
                "retrieval; do not treat the raw IP string itself as direct owner evidence."
            )
            query_input_text = (
                f"Now, you are given the query asset identifier (IP lookup key): {query_record_id}.\n"
                f"When requesting graph retrieval from the query asset, use exactly this ID: {query_record_id}.\n"
                f"Query asset locator: {target_info['url']}.\n"
                f"Query asset webpage text: {target_info['html']}.\n"
                f"Query asset domain name: {target_info['domain']}.\n"
                f"Query asset ASN: {target_info.get('asn')}.\n"
                f"Query asset BGP prefix: {target_info.get('bgp_prefix')}.\n"
                f"Query asset IP C-block: {target_info['c_block']}.\n"
                f"Query asset city: {target_info['city']}.\n"
                "The query asset owner label is hidden. Use the observable query fields and "
                "retrieved related records to decide whether more graph evidence is needed."
            )
        else:
            query_data_rule = (
                "The provided information includes the query record's own data (record ID, "
                "locator, webpage text when available, domain name, IP address, ASN, BGP "
                "prefix, IP C-block, and the city where the IP is located) as well as "
                "information about other related records."
            )
            query_input_text = (
                f"Now, you are given the query asset with ID: {query_record_id}, "
                f"locator: {target_info['url']}, webpage text: {target_info['html']}, "
                f"domain name: {target_info['domain']}, IP address: {target_info['ip']}, "
                f"ASN: {target_info.get('asn')}, BGP prefix: {target_info.get('bgp_prefix')}, "
                f"IP C-block: {target_info['c_block']}, and the city where the IP is located: "
                f"{target_info['city']}."
            )
        prompt = f"""
You are an assistant responsible for determining whether the provided information is sufficient to identify the owner of a query website with complete certainty.
Follow these rules exactly:

[Rules:] 1. {query_data_rule}
2. Related records refer to those whose webpage text is similar to that of the query website, or those that are reachable from the query website in a knowledge graph constructed with entities such as websites, HTML texts, domain names, IPs, IP C-blocks, BGP prefixes, ASNs, and locations. I will provide the IDs, webpage text, owner labels when available, and association paths between related records and the query website.
3. You must determine whether this information is sufficient to identify the owner with complete certainty. If it is sufficient, output "Yes" exactly, without any additional content. If it is not sufficient, output "No, further retrieval is needed: {{ID: xxx, Path: yyy}}", where ID is the exact query asset identifier or a related record ID shown in the input, and Path is one of: {allowed_path_text}. For the query asset, use its exact identifier, not its domain, city, C-block, ASN, BGP prefix, or placeholder text. Multiple retrieval needs should be separated by commas, with each in the format {{ID: xxx, Path: yyy}}.

[Inputs:] {query_input_text}
(The following is the information about other records related to the query website: {related_websites_info})

[Output:] Based on the above rules, determine whether the provided information is sufficient to identify, with complete certainty, the owner of the query website.
The result is:
"""
        return prompt

    @staticmethod
    def build_related_websites_context(evidence_items, include_raw_ip=True):
        if not evidence_items:
            return "None"

        lines = []
        for item in evidence_items:
            record_id = item.get("input_id") or item["website_id"]
            internal_key_fragment = ""
            if record_id != item["website_id"]:
                internal_key_fragment = f" Internal record key: {item['website_id']}."
            if item["owner_name"]:
                owner_fragment = f"The owner of this record is [{item['owner_name']}]."
                if item["owner_tags"]:
                    owner_fragment += f" The owner's tags are [{', '.join(item['owner_tags'])}]."
            else:
                owner_fragment = "The owner of this record is unknown."

            raw_ip_fragment = f"IP: {item.get('ip') or 'None'}. " if include_raw_ip else ""
            lines.append(
                "Record {website_id} ({url}) - association with the query asset: {association}."
                "{internal_key_fragment} "
                "Evidence score: {score:.3f}. Domain: {domain}. {raw_ip_fragment}ASN: {asn}. "
                "BGP prefix: {bgp_prefix}. IP C-block: {c_block}. City: {city}. "
                "Webpage text: {webpage_text}. {owner_fragment}".format(
                    website_id=record_id,
                    url=item["url"] or item["website_id"],
                    association=item["association"],
                    internal_key_fragment=internal_key_fragment,
                    score=float(item.get("score", 0.0)),
                    domain=item.get("domain") or "None",
                    raw_ip_fragment=raw_ip_fragment,
                    asn=item.get("asn") or "None",
                    bgp_prefix=item.get("bgp_prefix") or "None",
                    c_block=item.get("c_block") or "None",
                    city=item.get("city") or "None",
                    webpage_text=item["webpage_text"] or "None",
                    owner_fragment=owner_fragment,
                )
            )
        return "\n".join(lines)

    def build_identification_prompt(
        self,
        query_info,
        related_websites_info="None",
        owner_candidate_summary="None",
        query_context_mode="full",
    ):
        query_record_id = query_info.get("input_id") or query_info["id"]
        if query_context_mode == "input-only":
            query_context = f"""
Query asset ID: {query_record_id}
Query context mode: input-only. The query identifier is only a lookup key, not direct owner evidence. The query asset's own locator, webpage text, domain name, IP address, ASN, BGP prefix, IP C-block, and city are intentionally hidden unless they appear in retrieved related records.
Owner candidate summary: {owner_candidate_summary}
Related records information: {related_websites_info}
"""
            direct_evidence_rule = (
                "First examine the owner candidate summary and the retrieved related records. "
                "Do not infer the owner from the query identifier alone, and do not use hidden "
                "query self-fields as evidence."
            )
            ip_identifier_rule = (
                "Do not infer the owner from the query identifier alone."
            )
        elif query_context_mode == "paper-ip-key":
            query_context = f"""
Query asset identifier (IP lookup key): {query_record_id}
Query context mode: paper-ip-key. The query owner label is hidden. The IP identifier is only the lookup key and graph start node, not direct owner evidence.
Query asset locator: {query_info['url']}
Query asset webpage text: {query_info['html']}
Query asset domain name: {query_info['domain']}
Query asset ASN: {query_info.get('asn')}
Query asset BGP prefix: {query_info.get('bgp_prefix')}
Query asset IP C-block: {query_info['c_block']}
Query asset city: {query_info['city']}
Owner candidate summary: {owner_candidate_summary}
Related records information: {related_websites_info}
"""
            direct_evidence_rule = (
                "First examine the owner candidate summary, the query asset's visible webpage text, "
                "domain name, IP-derived C-block/ASN/BGP/location fields, and the retrieved related "
                "records. Do not infer the owner from the raw query IP identifier itself."
            )
            ip_identifier_rule = (
                "The raw query IP identifier is only a lookup key and graph start node; do not treat "
                "the IP string itself as direct owner evidence."
            )
        else:
            query_context = f"""
Query asset ID: {query_record_id}
Query asset locator: {query_info['url']}
Query asset webpage text: {query_info['html']}
Query asset domain name: {query_info['domain']}
Query asset IP address: {query_info['ip']}
Query asset ASN: {query_info.get('asn')}
Query asset BGP prefix: {query_info.get('bgp_prefix')}
Query asset IP C-block: {query_info['c_block']}
Query asset city: {query_info['city']}
Owner candidate summary: {owner_candidate_summary}
Related records information: {related_websites_info}
"""
            direct_evidence_rule = (
                "First examine the owner candidate summary, the query asset's own webpage text "
                "when available, the associated domain/IP infrastructure, and the retrieved "
                "related records. Prefer names that are explicitly and consistently supported "
                "in those sources."
            )
            ip_identifier_rule = (
                "Use IP-related information only when it is supported by the provided evidence."
            )
        prompt = f"""
{query_context}

Next, you need to identify the owner of the query website and generate tags for it, following these rules:
[Rules:] 1. You should attempt to identify the full official name of the owner. Names of platforms, products, services, portals, page titles, or topics appearing in the webpage text are not considered owners unless the evidence clearly shows that such a name is also the official owner name.
2. {direct_evidence_rule}
3. Owner labels attached to retrieved related records are candidate owner evidence. Use them together with the association paths, webpage text, domain, and infrastructure fields to judge whether they support the query website. Do not replace an explicit retrieved owner label with a more familiar brand or product name unless the evidence shows the retrieved label is not an owner.
4. Distinguish the owner from implementation or vendor clues. Phrases such as "designed by", "developed by", "powered by", hosting providers, CDN/cloud providers, or unrelated infrastructure neighbors should not override clearer ownership evidence.
5. {ip_identifier_rule}
6. The owner's tags may include the following two aspects. You should try to select appropriate terms from the lists below as tags; if none fit, you may create suitable ones yourself:
(1) Type of the owner: individual, enterprise, government agency, academic institution, non-profit organization, open community;
(2) Industry of the owner: government and public administration, public utilities, finance, legal industry, services, medical and biotechnology, media and entertainment, consumer goods and retail, education and research, energy and environment, transportation, real estate and construction, machinery and automation, automotive and aerospace, defense and aerospace, telecommunications, hardware manufacturing, software development, internet services, cybersecurity.
7. Provide the reasoning behind your identification, and explicitly mention the supporting retrieved evidence you relied on.
8. The output format should be: "Owner Name: xxx; Tags: xxx; Reason: xxx." Multiple tags should be separated by commas.
9. If you cannot identify the owner of the query website, output: "Owner Name: None; Tags: None; Reason: xxx." Only do this when the retrieved evidence is absent, too weak, or conflicting.

[Output] Identify the owner or organization of the query asset according to the above rules, generate tags for this owner, and provide the reason.
The result is:
"""
        return prompt

    def _generate_openai_compatible(self, prompt: str, purpose: str = "generic") -> Dict[str, Any]:
        api_key = self._resolve_api_key()
        if not api_key:
            raise RuntimeError(
                f"Missing API key for provider '{self.provider}'. "
                f"Set {PROVIDER_API_KEY_ENV_VARS[self.provider]} or pass api_key explicitly."
            )

        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a careful assistant for website owner identification. "
                        "Follow the user's output format exactly."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
        }
        if not (self.provider == "deepseek" and self.model_name == "deepseek-reasoner"):
            payload["temperature"] = self.temperature
        response_data = self._post_json(
            url=f"{self.base_url.rstrip('/')}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Connection": "close",
                "User-Agent": "MetaRAG/0.1",
            },
            payload=payload,
            request_label=purpose,
        )

        choices = response_data.get("choices") or []
        if not choices:
            raise RuntimeError(f"No choices returned from provider '{self.provider}'.")

        message = choices[0].get("message", {})
        content = message.get("content")
        text = self._flatten_response_text(content)
        if text:
            return {
                "text": text,
                "usage": self._extract_openai_usage(response_data),
                "usage_source": "api",
            }
        raise RuntimeError(f"Provider '{self.provider}' returned an empty message content.")

    def _generate_gemini(self, prompt: str, purpose: str = "generic") -> Dict[str, Any]:
        api_key = self._resolve_api_key()
        if not api_key:
            raise RuntimeError(
                "Missing API key for provider 'gemini'. "
                f"Set {PROVIDER_API_KEY_ENV_VARS['gemini']} or pass api_key explicitly."
            )

        payload = {
            "system_instruction": {
                "parts": [
                    {
                        "text": (
                            "You are a careful assistant for website owner identification. "
                            "Follow the user's output format exactly."
                        )
                    }
                ]
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}],
                }
            ],
            "generationConfig": {
                "temperature": self.temperature,
            },
        }
        response_data = self._post_json(
            url=f"{self.base_url.rstrip('/')}/models/{self.model_name}:generateContent?key={api_key}",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Connection": "close",
                "User-Agent": "MetaRAG/0.1",
            },
            payload=payload,
            request_label=purpose,
        )

        candidates = response_data.get("candidates") or []
        if not candidates:
            raise RuntimeError("No candidates returned from provider 'gemini'.")

        content = candidates[0].get("content", {})
        text = self._flatten_response_text(content.get("parts"))
        if text:
            return {
                "text": text,
                "usage": self._extract_gemini_usage(response_data),
                "usage_source": "api",
            }
        raise RuntimeError("Provider 'gemini' returned an empty content.")

    def _resolve_api_key(self) -> Optional[str]:
        if self.api_key:
            return self._normalize_api_key(self.api_key)
        env_var = PROVIDER_API_KEY_ENV_VARS.get(self.provider)
        raw_api_key = os.getenv(env_var) if env_var else None
        return self._normalize_api_key(raw_api_key)

    def has_configured_api_key(self) -> bool:
        return bool(self._resolve_api_key())

    def _post_json(
        self,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        request_label: str = "generic",
    ) -> Dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        response_body = None
        for attempt in range(1, self.max_retries + 1):
            self._print_console_safe(
                f"[LLM Request] provider={self.provider} purpose={request_label} "
                f"attempt={attempt}/{self.max_retries} timeout={self.timeout_seconds}s model={self.model_name}"
            )
            try:
                response_body = self._post_json_once(url, headers, payload, body)
                break
            except urllib.error.HTTPError as exc:
                error_body = exc.read().decode("utf-8", errors="replace")
                if self._should_retry_http_error(exc.code) and attempt < self.max_retries:
                    self._sleep_before_retry(
                        attempt=attempt,
                        reason=f"HTTP {exc.code}",
                    )
                    continue
                raise RuntimeError(
                    f"LLM API HTTP error {exc.code} from provider '{self.provider}': {error_body}"
                ) from exc
            except (urllib.error.URLError, ssl.SSLError, TimeoutError) as exc:
                if attempt < self.max_retries:
                    self._sleep_before_retry(
                        attempt=attempt,
                        reason=f"connection error: {exc}",
                    )
                    continue
                raise RuntimeError(
                    f"LLM API connection error for provider '{self.provider}': {exc}"
                ) from exc

        try:
            return json.loads(response_body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Invalid JSON response from provider '{self.provider}': {response_body[:500]}"
            ) from exc

    def _post_json_once(
        self,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        body: bytes,
    ) -> str:
        if requests is not None:
            try:
                response = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_seconds,
                )
            except requests.RequestException as exc:
                raise urllib.error.URLError(exc) from exc

            if response.status_code >= 400:
                raise urllib.error.HTTPError(
                    url=url,
                    code=response.status_code,
                    msg=response.reason,
                    hdrs=response.headers,
                    fp=_HTTPErrorBody(response.text),
                )
            return response.text

        request = urllib.request.Request(url=url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            return response.read().decode("utf-8")

    def _sleep_before_retry(self, attempt: int, reason: str) -> None:
        delay_seconds = self.retry_backoff_seconds * (2 ** (attempt - 1))
        self._print_console_safe(
            f"[LLM Retry] provider={self.provider} next_attempt={attempt + 1}/{self.max_retries} "
            f"wait={delay_seconds:.1f}s reason={reason}"
        )
        if delay_seconds > 0:
            time.sleep(delay_seconds)

    @staticmethod
    def _print_console_safe(text: str) -> None:
        try:
            print(text)
        except UnicodeEncodeError:
            encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
            sys.stdout.buffer.write((text + "\n").encode(encoding, errors="replace"))
            sys.stdout.flush()

    @staticmethod
    def _should_retry_http_error(status_code: int) -> bool:
        return status_code in {408, 409, 425, 429, 500, 502, 503, 504}

    @staticmethod
    def _flatten_response_text(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            text_parts = []
            for item in content:
                if isinstance(item, str):
                    text_parts.append(item)
                elif isinstance(item, dict):
                    if "text" in item and isinstance(item["text"], str):
                        text_parts.append(item["text"])
                    elif "content" in item and isinstance(item["content"], str):
                        text_parts.append(item["content"])
            return "\n".join(part.strip() for part in text_parts if part and part.strip()).strip()
        if isinstance(content, dict):
            if "text" in content and isinstance(content["text"], str):
                return content["text"].strip()
            if "parts" in content:
                return MetaRAG_LLM._flatten_response_text(content["parts"])
        return str(content).strip()

    @staticmethod
    def _normalize_api_key(value: Optional[str]) -> Optional[str]:
        if value is None:
            return None

        normalized = value.strip()
        if (
            len(normalized) >= 2
            and normalized[0] == normalized[-1]
            and normalized[0] in {"'", '"'}
        ):
            normalized = normalized[1:-1].strip()
        return normalized or None

    @staticmethod
    def _extract_openai_usage(response_data: Dict[str, Any]) -> Optional[Dict[str, int]]:
        usage = response_data.get("usage")
        if not isinstance(usage, dict):
            return None
        total_tokens = MetaRAG_LLM._safe_int(usage.get("total_tokens"))
        prompt_tokens = MetaRAG_LLM._safe_int(usage.get("prompt_tokens"))
        completion_tokens = MetaRAG_LLM._safe_int(usage.get("completion_tokens"))
        if total_tokens is None and prompt_tokens is None and completion_tokens is None:
            return None
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }

    @staticmethod
    def _extract_gemini_usage(response_data: Dict[str, Any]) -> Optional[Dict[str, int]]:
        usage = response_data.get("usageMetadata")
        if not isinstance(usage, dict):
            return None
        total_tokens = MetaRAG_LLM._safe_int(usage.get("totalTokenCount"))
        prompt_tokens = MetaRAG_LLM._safe_int(usage.get("promptTokenCount"))
        completion_tokens = MetaRAG_LLM._safe_int(usage.get("candidatesTokenCount"))
        if total_tokens is None and prompt_tokens is None and completion_tokens is None:
            return None
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }

    @staticmethod
    def _safe_int(value: Any) -> Optional[int]:
        try:
            if value is None:
                return None
            return int(value)
        except (TypeError, ValueError):
            return None
