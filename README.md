<p align="center">
  <img src="docs/images/banner.svg" alt="Visual search: find it by words or by photo" width="100%">
</p>
 
<p align="center">
  <a href="https://github.com/JNFernandes/visual-search/actions/workflows/ci.yml"><img src="https://github.com/JNFernandes/visual-search/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-CUDA_13-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/CLIP-ViT--B%2F32-534AB7" alt="CLIP">
  <img src="https://img.shields.io/badge/FAISS-vector_index-2F6FD6" alt="FAISS">
  <img src="https://img.shields.io/badge/ONNX_Runtime-005CED?logo=onnx&logoColor=white" alt="ONNX Runtime">
  <img src="https://img.shields.io/badge/TensorRT-76B900?logo=nvidia&logoColor=white" alt="TensorRT">
  <img src="https://img.shields.io/badge/MLflow-3-0194E2?logo=mlflow&logoColor=white" alt="MLflow 3">
  <img src="https://img.shields.io/badge/Prefect-3-024DFD?logo=prefect&logoColor=white" alt="Prefect 3">
  <img src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white" alt="Docker">
</p>
 
<p align="center">
  <b>Multimodal product search: type what you want, or show a photo.</b><br>
  CLIP fine-tuned on the shop's own labels, an exact FAISS index, TensorRT inference,<br>
  and monitoring that works without labels by watching the queries themselves.
</p>
 
---
 
## Overview
 
A shopper types *"women black flats"*, uploads a photo, or clicks **more like this**. The search returns the 10 closest products from a catalogue of **42,426** in about **10 milliseconds**.
 
This is **Phase 3** of an ML engineering series, built on my [MLOps platform](https://github.com/JNFernandes/mlops-platform) like [Phase 1](https://github.com/JNFernandes/predictive-maintenance) and [Phase 2](https://github.com/JNFernandes/fraud-detection). It implements the platform's `BaseDataset` and `ModelAdapter` contracts. From the platform it reuses experiment tracking, the registry and the champion/challenger gate, Prefect pipelines and Evidently drift detection. The new parts are about **deep learning in production**: fine-tuning, vector search, model export and GPU inference.
 
<table>
<tr>
<td width="33%" valign="top">
 
**🎯 +54 % better search**<br>
Fine-tuning CLIP on the catalogue's labels raised nDCG@10 from **0.381 to 0.586** on products it never saw. "More like this" improved the most: **+61 %**.
 
</td>
<td width="33%" valign="top">
 
**⚡ 3.8x faster, same results**<br>
Exported to ONNX and compiled with TensorRT: **2.0 ms** per photo instead of 7.6 ms, **5.8x** the throughput, nDCG unchanged (0.5862 → 0.5859).
 
</td>
<td width="33%" valign="top">
 
**🔭 Monitoring without labels**<br>
Searches have no "correct answer" coming back. The system watches the queries themselves: how close the best result is, and whether the queries still look like the test queries.
 
</td>
</tr>
</table>
 
---
 
## The data
 
**Fashion product images**: two Hugging Face copies of the same catalogue, joined on the product id. One copy has the product details (gender, type, colour, name), the other the sharp 384×512 photos. Together that's **42,426 products**: 20,298 apparel, 11,088 accessories, 9,152 footwear, and 141 article types.
 
What the exploration found (`notebooks/01_explore.ipynb`):
 
| Finding | Consequence |
|---|---|
| Only **30,085 unique names**: colour variants share one | split by **name**, so near-duplicates never end up in both train and test |
| Many products are equally right for a query | a result is **relevant** if it matches the query's attributes, not one product id |
| Zero-shot CLIP: 33.6 % top-1 on the article type, 0 % on Flats, Sandals, Kurtas, Tops | look-alike types need the shop's own labels → fine-tuning |
| Text search already looks good, "more like this" doesn't | evaluate both kinds of query, and gate on their average |
 
**Splits** (by name hash): train **29,622** · validation **6,367** · test **6,437** products.
 
**Queries with known answers**, built per split:
- **text → photo:** *"women black flats"* for every (gender, colour, type) with at least 3 products. Relevant = all of them.
- **photo → photo:** 1,000 product photos. Relevant = the other products with the same type and colour.
 
**Metrics:** recall@1/5/10, precision@10, MRR@10 and **nDCG@10**. The gate uses the **mean of text and photo nDCG@10**.
 
---
 
## How the search works
 
<p align="center">
  <img src="docs/images/space.svg" alt="One space for words and photos" width="100%">
</p>
 
CLIP has two towers that write texts and photos as **512 numbers each, in the same space**. *"Women black flats"* lands next to photos of black flats. Search means finding the nearest product vectors.
 
**The index.** FAISS holds the 42,426 catalogue vectors. It was benchmarked against the exact search on the real catalogue, and on a simulated 1M one:
 
| | 42k products | 1M products (simulated) |
|---|---|---|
| **Flat** (exact) | **3.1 ms**, exact | 55 ms |
| IVF `nprobe=64` | 1.8 ms, recall 99.97 % | **7.7 ms, recall 99.4 %** |
| HNSW `ef_search=128` | 0.3 ms, recall 98.1 % | 0.3 ms, recall 87.6 % |
 
At 42k products, an exact search in 3 ms leaves nothing worth approximating, so the API uses **Flat**. IVF would be the choice past a few hundred thousand products. HNSW struggled with text queries, which land outside the graph of photos, and with clumps of near-duplicates. That's a reminder that an approximate index has to be measured on **your** data.
 
---
 
## Fine-tuning
 
<p align="center">
  <img src="docs/images/finetune.svg" alt="Teaching CLIP the shop's meaning of similar" width="100%">
</p>
 
The pipeline trains two candidates in one Prefect flow and lets the gate decide:
 
1. **`clip_b32`:** CLIP ViT-B/32 as it comes (zero-shot). It beat the bigger ViT-B/16 (0.381 vs 0.376), which is also 3x slower.
2. **`clip_b32_ft`:** the same model trained on the train split for 3 epochs.
 
**The loss** has two parts:
- **photo ↔ caption:** each photo should be closest to its caption, *"gender colour type"*. Products in a batch that share a caption are **all right answers**; plain CLIP training would treat them as mistakes.
- **photo ↔ photo:** photos with the same type and colour pull together. That's exactly what "more like this" is scored on.
 
**What's trained:** only the top of the model, the last 2 blocks of each tower plus the projections (21M of 151M parameters). That uses less GPU memory and keeps what CLIP already knows.
 
**Which epoch is kept:** the best one on validation. The test set stays untouched until the gate, and its score (0.586) matches validation (0.588).
 
**What's still hard:** Tunics, Tops and Kurtas, and Flats vs other flat shoes. Their labels overlap in the catalogue itself, so part of the remaining error is in the data, not in the model.
 
---
 
## Serving and monitoring
 
<p align="center">
  <img src="docs/images/production.svg" alt="Serving fast, and noticing when the world changes" width="100%">
</p>
 
### Serve
 
The champion is exported to **ONNX**, and TensorRT compiles it for the GPU. The image tower runs in FP16; TensorRT 11 takes its precision from the graph, so the FP16 model is exported as its own file.
 
| Runtime | one photo | one text | photos / s | nDCG@10 |
|---|---|---|---|---|
| PyTorch | 7.6 ms | 7.0 ms | 409 | 0.5862 |
| ONNX Runtime (GPU) | 4.3 ms | 4.8 ms | 769 | 0.5860 |
| **TensorRT** | **2.0 ms** | **3.1 ms** | **2,377** | **0.5859** |
 
After TensorRT, **decoding and resizing a photo on the CPU (3.7 ms) costs more than the model**: the bottleneck has moved out of the model.
 
```mermaid
sequenceDiagram
    autonumber
    participant U as Shopper
    participant A as FastAPI
    participant E as Encoder (TensorRT)
    participant F as FAISS index
    participant L as Query log
 
    U->>A: GET /search?q=women black flats
    A->>E: 77 tokens → text tower
    E-->>A: 512-number vector
    A->>F: 10 nearest of 42,426 (exact)
    F-->>A: product ids + similarities
    A->>L: query, best score, time, vector
    A-->>U: top 10 · model v2 · ~8 ms
```
 
| Endpoint | Purpose |
|---|---|
| `GET /search?q=...&k=10&gender=Women` | text search |
| `POST /search/image` | search with a photo (upload) |
| `GET /similar/{product_id}` | more like this (never the product itself) |
| `GET /health` | model version, runtime, index, products |
| `GET /metrics` | Prometheus: requests, latency per stage (encode / search), best-result similarity |
 
**One model version, two files.** The API serves the index (`build_index`) and the encoder (`onnx_export`) from disk, with no MLflow needed. The index records which model made its vectors, and the API **refuses to start** if the encoder is from another version. A mismatch wouldn't crash anything: it would silently return confident nonsense.
 
### Monitor
 
Search has no correct answer coming back later, so `search-monitoring` watches what it **can** measure on every query:
 
1. **Unanswered queries:** the similarity of the best result. "Low" means below the test queries' 5th percentile, so about 5 % of normal traffic.
2. **Query drift:** the 512-number query vectors are projected onto the test queries' **10 main PCA directions**, and Evidently compares those columns. It's the same tabular drift check as Phase 1, applied to embeddings.
 
`replay` sends normal traffic, then shifted traffic: phone photos (tilted, cropped, dim, blurry), plus texts where half ask for things the shop doesn't sell.
 
| | Normal | Shifted |
|---|---|---|
| text: nothing close in the catalogue | 3 % | **51 %** |
| text: drifted directions | 0 % | **100 %** |
| photo: lower similarity than usual | 0 % | **85 %** |
| photo: drifted directions | 0 % | **90 %** |
| alerts | none | **4** |
 
**Drift doesn't mean the results got worse.** It means the 0.586 measured on clean test queries no longer describes what shoppers experience. The fix is to label a sample of the new queries and re-evaluate. The photo threshold is calibrated on studio photos, so it's strict for phone photos; with real traffic it should be recalibrated on a few hundred real uploads.
 
---
 
## Getting started
 
### Prerequisites
 
- [uv](https://docs.astral.sh/uv/), Git, and the [MLOps platform](https://github.com/JNFernandes/mlops-platform) cloned next to this repo:
 
```
ml-engineering/
├── platform/mlops-platform/
└── projects/visual-search/   ← this repo
```
 
- An NVIDIA GPU for training and TensorRT (developed on an RTX 5050 Laptop, 8 GB). Without one, everything except TensorRT runs on CPU, more slowly.
- Optional: [Docker Desktop](https://www.docker.com/products/docker-desktop/).
 
### Train, index, serve, monitor
 
```powershell
uv sync
uv run dvc pull                                         # raw data
uv run prefect server start                             # second terminal
uv run python -m visual_search.pipeline                 # zero-shot + fine-tuned → gate
uv run python -m visual_search.build_index              # embed the catalogue with @champion
uv run python -m visual_search.index_benchmark          # Flat vs IVF vs HNSW (--scale 1000000)
uv run python -m visual_search.inference_benchmark      # ONNX export + PyTorch vs ONNX Runtime vs TensorRT
uv run uvicorn visual_search.api:app --port 8001        # http://127.0.0.1:8001/docs
uv run python -m visual_search.replay --n 300 --shift   # third terminal
uv run python -m visual_search.monitoring --window 150
```
 
| | URL |
|---|---|
| 🧪 MLflow (`uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`) | http://127.0.0.1:5000 |
| 🔄 Prefect | http://127.0.0.1:4200 |
| ⚡ API docs | http://127.0.0.1:8001/docs |
| 📊 Drift reports | `data/monitoring/reports/{text,image}_drift.html` |
 
### Docker
 
The container runs **ONNX Runtime on CPU**, so it works on any machine. The index and the encoder are mounted from `models/`, and the query log is written to `data/monitoring/`, where `search-monitoring` reads it.
 
```powershell
uv run python -m visual_search.build_index
uv run python -m visual_search.onnx_export
docker compose up --build                                # → http://127.0.0.1:8001/docs
```
 
---
 
## Tests & CI
 
```powershell
uv run pytest
```
 
Tests use a **1 MB random CLIP** (`hf-internal-testing/tiny-random-CLIPModel`) and a generated mini-catalogue, so they run on CPU in seconds.
 
| Suite | Covers |
|---|---|
| `test_dataset.py` | the join, validation fails fast, split by name, queries with known answers |
| `test_metrics.py` | recall, precision, nDCG and MRR on hand-made rankings; never the product itself |
| `test_clip_model.py` | embeddings normalized, the adapter evaluates, the saved model embeds text and photos |
| `test_fine_tuning.py` | several right answers share the target, only the top trains, the best epoch is kept |
| `test_index.py` | Flat is exact, IVF/HNSW recall, save/load keeps the model version, embeddings cached per version |
| `test_runtimes.py` | **ONNX gives PyTorch's vectors**, FP16 stays close, same nDCG; TensorRT (GPU only) |
| `test_api.py` | search, filters, upload, 404, metrics, query log, **refuses a mismatched encoder** |
| `test_monitoring.py` | quiet on test-like queries, both alerts on new ones, end to end |
 
```mermaid
flowchart LR
    A([git push]) --> B[clone platform]
    B --> C[uv sync --frozen]
    C --> D[ruff check]
    D --> E[ruff format --check]
    E --> F[pytest · CPU]
    F --> G[docker build]
    G --> H([✅ green commit])
 
    style A fill:#534AB7,color:#fff,stroke:none
    style H fill:#1D9E75,color:#fff,stroke:none
    style F fill:#D85A30,color:#fff,stroke:none
    style G fill:#2F6FD6,color:#fff,stroke:none
```
 
---
 
## Project structure
 
```
visual-search/
├── src/visual_search/
│   ├── config.py              data folders, split shares, query settings
│   ├── dataset.py             FashionDataset: join · validate · split by name · queries
│   ├── queries.py             text and photo queries with known relevant products
│   ├── encoder.py             CLIP: photos and texts → normalized vectors
│   ├── metrics.py             recall, precision, nDCG, MRR per query
│   ├── training.py            fine-tuning loss (several right answers) and loop
│   ├── models/
│   │   ├── clip_model.py      zero-shot CLIP adapter + the saved search model
│   │   └── fine_tuned_clip.py fine-tuned CLIP adapter (best epoch on validation)
│   ├── pipeline.py            training flow: candidates → gate on nDCG@10
│   ├── index.py               FAISS Flat / IVF / HNSW, tagged with the model version
│   ├── build_index.py         embed the catalogue with @champion → models/index
│   ├── index_benchmark.py     exact vs approximate: recall, latency, memory
│   ├── onnx_export.py         @champion → ONNX (fp32, fp16 image tower)
│   ├── runtimes.py            PyTorch / ONNX Runtime / TensorRT, one interface
│   ├── inference_benchmark.py speed and nDCG for each runtime
│   ├── api.py                 search API
│   ├── query_log.py           one JSON line per search
│   ├── replay.py              normal and shifted traffic
│   └── monitoring.py          unanswered queries + embedding drift
├── tests/                     pytest suite (tiny CLIP, generated catalogue)
├── notebooks/01_explore.ipynb exploration and findings
├── docs/images/               diagrams used in this README
├── Dockerfile · docker-compose.yml
├── .github/workflows/ci.yml   lint · format · tests · image build
└── pyproject.toml / uv.lock
```
 
---
 
## Design decisions
 
| Decision | Why |
|---|---|
| **Split by product name** | Colour variants share a name; a random split would test on near-copies of training products. |
| **Relevance from attributes** | A query like "women black flats" has dozens of right answers, not one product id. |
| **Gate on the mean of text and photo nDCG@10** | Both kinds of search matter; optimizing one could quietly break the other. |
| **Fine-tune only the top blocks** | The bottom layers already see shapes and colours; less memory, less forgetting. |
| **Several right answers in the loss** | Plain CLIP training treats products with the same caption as mistakes. |
| **Exact Flat index at 42k** | 3 ms and exact; approximation is for when the catalogue grows, and it's re-benchmarked then. |
| **Serve files, not the registry** | Portable (Docker, any machine). The index and the encoder carry the model version, and the API checks they match. |
| **TensorRT locally, ONNX Runtime in Docker** | TensorRT engines are tied to one GPU and TensorRT version; ONNX runs anywhere from the same export. At scale, NVIDIA's Triton server would host the TensorRT engine on Linux GPU machines. |
| **Monitor queries, not labels** | Search has no ground truth coming back; similarity and drift are measurable on every query. |
 
---
 
## Roadmap
 
| Phase | Project | Status |
|---|---|---|
| 0 | [MLOps platform](https://github.com/JNFernandes/mlops-platform) | ✅ |
| 1 | [Predictive maintenance](https://github.com/JNFernandes/predictive-maintenance) | ✅ |
| 2 | [Fraud detection](https://github.com/JNFernandes/fraud-detection) | ✅ |
| **3** | **Multimodal visual search** *(this repo)* | ✅ |
| 4 | Synthetic data factory: diffusion LoRA, MVTec AD | next |
| 5 | 3D generative *(optional)*: Gaussian splatting | |
 
---
 
## License
 
MIT
 