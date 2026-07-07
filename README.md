# MetaRAG Reproduction Core Code

这是 MetaRAG 论文复现的核心代码整理版，适合上传 GitHub 或发给师兄检查。这个包只保留代码、示例数据和运行说明，不包含原始大数据、实验输出、API key、论文 PDF。

## 已包含内容

| 文件 | 作用 |
|---|---|
| `main.py` | 单条样本的 MetaRAG 主流程入口 |
| `evaluate_metarag.py` | 批量评估入口，统计 owner 识别结果 |
| `guided_retrieval_experiment.py` | 改进版/引导式检索实验脚本 |
| `dataset.py` | 读取并标准化网站/IP/owner 数据 |
| `knowledge_graph.py` | 构建 MetaRAG 异构知识图谱与元路径检索 |
| `llm_reasoner.py` | LLM 调用、动态检索 prompt、最终推理 prompt |
| `scorer.py` | 路径打分与候选证据排序 |
| `config.py` | 全局参数、元路径名称、LLM 配置 |
| `prepare_oner_metarag_dataset.py` | ONER 数据转换为 MetaRAG 输入格式 |
| `prepare_ip_org_dataset.py` | IP-owner 数据转换为 MetaRAG 输入格式 |
| `enrich_network_metadata.py` | 域名解析、ASN、BGP 前缀、C 段补全 |
| `enrich_geo_metadata.py` | IP 地理位置补全 |
| `diagnose_path_availability.py` | 诊断不同元路径是否可用 |
| `analyze_error_flows.py` | 分析错误样本与失败路径 |
| `paper_like_dynamic_probe.py` | 接近论文流程的动态检索 probe |
| `sample/` | 小型 ONER 示例数据 |

## 没有包含的内容

这些文件不建议上传 GitHub：

- `.env`：里面可能有 API key
- `data/`：包含实验数据、图片、结果文件，体积大且可能敏感
- `outputs/`：PPT、分析图、临时输出
- `ipdb.tsv`、`ip_org.tsv`、`ipasn*.dat`：大规模 IP 数据
- `MetaRAG.pdf`、`MetaRAG_txt.txt`：论文原文或提取文本，版权不一定适合公开
- `pyasn-master/`：第三方库源码，建议用 pip 安装或单独说明

## 环境安装

```bash
pip install -r requirements.txt
```

如果只想跑通流程、不调用真实大模型，可以使用 debug 后端：

```bash
python main.py --data data/example_websites.jsonl --backend debug --list-queries
```

如果要复现实验里的真实 LLM 推理，需要配置 API key。复制 `.env.example` 为 `.env`，再填入自己的 key：

```bash
cp .env.example .env
```

Windows PowerShell 可以手动复制：

```powershell
Copy-Item .env.example .env
```

## 数据输入格式

MetaRAG 支持 `json / jsonl / csv / tsv`。标准字段建议包含：

```text
website_id, url, html_text, domain, ip, asn, bgp_prefix, c_block, city, country, owner_id, owner_name, owner_tags, split
```

其中：

- `split` 通常为 `train / val / test`
- 构图时默认隐藏 `val / test` 的 owner 标签
- `train` 中的 owner 可作为检索证据
- 查询样本可以用 `website_id` 或 `ip` 作为入口

## MetaRAG 元路径

代码中实现的主要元路径如下：

```text
m1: same primary domain
m2: similar webpage content
m3: same IP C-block
m4: same IP-geolocated city
m5: same BGP prefix
m6: same ASN
```

流程可以概括为：

1. 从网站/IP 数据构建异构知识图谱
2. 对查询样本隐藏真实 owner
3. LLM 根据当前证据选择要检索的元路径
4. 系统按元路径从图中找相关网站或 IP 记录
5. 将检索结果反馈给 LLM
6. 多轮检索后输出最终 owner
7. 与真实 owner 对比，统计准确率

## 单条样本运行

```bash
python main.py \
  --data data/example_websites.jsonl \
  --query-split test \
  --backend debug \
  --list-queries
```

指定某个查询 ID：

```bash
python main.py \
  --data data/example_websites.jsonl \
  --query-id example_id \
  --backend api \
  --provider openai
```

## 批量评估

```bash
python evaluate_metarag.py \
  --data data/example_websites.jsonl \
  --query-splits test \
  --hide-splits val test \
  --backend api \
  --provider openai \
  --max-queries 100 \
  --output data/eval_results.csv \
  --metrics-output data/eval_metrics.json
```

## 引导式检索实验

```bash
python guided_retrieval_experiment.py \
  --data data/example_websites.jsonl \
  --query-splits test \
  --query-input-field ip \
  --query-context-mode paper-ip-key \
  --strategy identity-first \
  --final-decision-mode guided \
  --max-queries 100 \
  --output-prefix data/guided_retrieval_experiment
```

## GitHub 上传建议

推荐仓库名：

```text
metarag-reproduction
```

上传前确认 `.gitignore` 生效，不要把 `.env`、`data/`、`outputs/`、PDF、大型 TSV/DAT 文件提交上去。

