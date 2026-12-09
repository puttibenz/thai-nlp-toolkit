# Thai NLP Toolkit

[![CI](https://github.com/puttibenz/thai-nlp-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/puttibenz/thai-nlp-toolkit/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.103%2B-009688?logo=fastapi&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A **custom multi-task Thai NLP framework (~13.0M parameters) built from scratch in pure PyTorch** — with **zero pretrained Transformer weights or Hugging Face model backbones**. A single shared 6-layer Pre-Norm Transformer encoder and custom 32k SentencePiece BPE tokenizer jointly serve three downstream Thai NLP tasks:

1. **Named Entity Recognition (NER)** — token-level BIO tagging (`PERSON`, `ORGANIZATION`, `LOCATION`)
2. **Sentiment Analysis** — sentence-level classification (`negative`, `neutral`, `positive`)
3. **Extractive Question Answering (QA)** — start/end span localization over Thai context passages

---

## Architecture

Every layer — scaled dot-product multi-head self-attention, sinusoidal positional encoding, Pre-Norm Transformer encoder blocks, task-weighted multi-task loss, mixed-precision (`torch.amp`) interleaved trainer, and FastAPI serving layer — is implemented cleanly from scratch in PyTorch.

```mermaid
flowchart TD
    A["Raw Thai Text / Question + Context"] --> B["Thai Preprocessing (NFC, ZWSP strip, digit/tone normalization)"]
    B --> C{"Task Tokenization"}
    C -->|"NER"| D["PyThaiNLP word_tokenize + per-word SentencePiece BPE (32k)"]
    C -->|"Sentiment / QA"| E["Custom SentencePiece BPE (32k vocab trained on Thai Wikipedia)"]
    D --> F["Token Embedding (32k x 256) + Sinusoidal Positional Encoding"]
    E --> F
    F --> G["6x Pre-Norm Transformer Encoder (d_model=256, 8 heads, d_ff=1024, GELU)"]
    G --> H1["NERHead (Linear 256 -> 7 BIO tags)"]
    G --> H2["SentimentHead (CLS -> MLP -> 3 classes)"]
    G --> H3["QAHead (Linear 256 -> start/end logits + joint span search)"]
```

### Model & Parameter Breakdown

| Component | Configuration | Parameters | Share |
|---|---|---:|---:|
| `encoder.embedding` | `vocab=32,000`, `d_model=256`, sinusoidal PE | 8,192,512 | 63.04% |
| `encoder.blocks` (6 layers) | `num_heads=8`, `d_ff=1024`, GELU, Pre-Norm | 4,733,952 | 36.43% |
| `encoder.norm` | Final `LayerNorm(256)` | 512 | < 0.01% |
| **Shared Encoder Total** | **6-Layer Custom Transformer** | **12,926,976** | **99.47%** |
| `ner_head` | Token classification (`7` BIO labels) | 1,799 | 0.01% |
| `sentiment_head` | `[CLS]` + `Linear(256,256)` + `Tanh` + `Linear(256,3)` | 66,563 | 0.51% |
| `qa_head` | Extractive start/end pointer (`Linear(256,2)`) | 514 | < 0.01% |
| **Total Trainable Parameters** | | **12,995,852** | **100.00%** |

### Training Datasets

| Task | Dataset | Train | Val | Test | Evaluation Metric |
|---|---|---:|---:|---:|---|
| **Tokenizer Corpus** | Thai Wikipedia (`wikimedia/wikipedia`, `20231101.th`) | 2M lines | — | — | 32,000 BPE subwords |
| **NER** | ThaiNER v2.2 (`pythainlp/thainer-corpus-v2.2`) | 4,379 | 1,475 | 1,472 | Entity-level CoNLL F1 |
| **Sentiment** | Wisesight Sentiment (`pos`/`neu`/`neg`, excluding `q`) | 21,152 | 2,362 | 2,614 | Accuracy & Macro-F1 |
| **Extractive QA** | iApp Thai Wiki QA (`wannaphong/iapp_wiki_qa_squad`) | 5,761 | 742 | 739 | SQuAD EM & F1 (Thai char-F1 fallback) |

---

## Benchmarks & Inference Latency

Full machine-readable metrics and error examples are recorded in [`docs/eval_results.json`](docs/eval_results.json).

### Downstream Test-Set Performance

| Model | Params | Pretraining | NER F1 | Sent Acc | Sent Macro-F1 | QA EM | QA F1 |
|---|---:|---|---:|---:|---:|---:|---:|
| **Multi-Task (`checkpoint_best`, step 500)** *(early raw-loss min)* | 13.0M | None (Scratch) | 0.3790 | 0.6672 | 0.5791 | 0.0122 | 0.1040 |
| **Multi-Task (`checkpoint_final`, step 50,000)** | **13.0M** | **None (Scratch)** | **0.6359** | 0.6909 | **0.6437** | 0.0812 | 0.2238 |
| **QA Fine-Tuned (`checkpoint_qa_finetuned_final/checkpoint_best`)** | **13.0M** | **None (Scratch)** | 0.6265 | **0.6920** | 0.6407 | **0.0866** | **0.2340** |
| *Reference: `wangchanberta-base-wiki-spm`* | *105M* | *Wikipedia MLM* | *0.5664†* | — | *0.6013†* | — | — |
| *Reference: `wangchanberta-base-att-spm-uncased`* | *105M* | *78.5 GB Thai MLM* | *0.8649†* | — | *0.6705†* | — | *0.6346‡* |

> **Per-entity NER breakdown (`checkpoint_final`, step 50,000):** Precision `0.6451` | Recall `0.6269` | Overall F1 `0.6359` (`ORGANIZATION`: `0.6533`, `PERSON`: `0.6411`, `LOCATION`: `0.6054`).
>
> **Literature baseline notes:** † WangchanBERTa paper ([Lowphansirikul et al., 2021](https://arxiv.org/abs/2101.09635)) reports ThaiNER v1.3 (13 tags) and 4-class Wisesight Sentiment (incl. `q`); ‡ Word-level F1 baseline on iApp Wiki QA from [Phakmongkol et al., 2021](https://www.mdpi.com/2076-3417/11/21/10267). Listed strictly as contextual reference for pretrained 105M RoBERTa models vs. this 13.0M scratch architecture.

### Single-Sample CPU Inference Latency

Measured with [`scripts/benchmark_inference.py`](scripts/benchmark_inference.py) (`batch_size=1`, 10 warmup + 100 timed runs, PyTorch `2.15.0+cpu`, 2-vCPU x86_64 Linux):

| Scenario | Sequence Length | Mean (ms) | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|
| **NER** | 64 | 12.58 | 12.32 | 14.44 |
| **NER** | 128 | 29.08 | 28.31 | 37.12 |
| **Sentiment** | 64 | 11.61 | 11.50 | 12.49 |
| **Sentiment** | 128 | 29.57 | 27.90 | 42.42 |
| **QA** *(encoder + joint span search)* | 256 | 100.26 | 99.25 | 109.05 |

---

## Honest Limitations, Training Findings & Error Analysis

Building a Transformer from scratch without self-supervised pretraining reveals clear, informative trade-offs:

1. **Why a 13M Scratch Model Plateaus at ~0.64 (NER/Sentiment) & ~0.23 F1 (QA):**
   - Only **31,292** supervised training samples across all three tasks are available to learn 32k subword embeddings (63% of total parameters) plus 6 Transformer layers from random initialization.
   - **Extractive QA suffers most from missing MLM pretraining:** NER and Sentiment can rely heavily on surface cues and local lexical patterns (`นาย...`, `บริษัท...`, `ดีมาก`), whereas SQuAD-style QA requires deep semantic question-passage alignment across Thai paraphrases — exactly what masked language modeling provides.
2. **Multi-Task Checkpointing & Catastrophic Forgetting Findings:**
   - **Early raw-loss checkpoint trap:** `checkpoint_best` froze at `step 500` (`NER F1 0.3790`, `QA F1 0.1040`) because unweighted summed validation loss hit a transient minimum early before token-level and span-level metrics converged at `step 50,000` (`NER F1 0.6359`, `Sent Macro-F1 0.6437`).
   - **Phase-2 QA fine-tuning trade-off:** Unfreezing the top 2 encoder layers in [`scripts/finetune_qa.py`](scripts/finetune_qa.py) improved QA (`EM 0.0812 → 0.0866`, `F1 0.2238 → 0.2340`) at the cost of slight regression on NER (`0.6359 → 0.6265`) and Sentiment Macro-F1 (`0.6437 → 0.6407`).

### Concrete Error Samples (Test Split)

All examples below are exported directly in [`docs/eval_results.json`](docs/eval_results.json):

- **NER — Entity Boundary Drift & Truncation (no CRF transition constraints):**
  - Input: `"กระทรวงวัฒนธรรมต้านตั้งเลิฟแลนด์ที่พัทยา"`
  - Gold: `[กระทรวงวัฒนธรรม (ORG), พัทยา (LOC)]` vs. Pred: `[กระทรวงวัฒนธรรมต้าน (ORG)]` *(verb `"ต้าน"` absorbed into organization span; missed `"พัทยา"`)*
  - Input: `"...ตัวแทนของนางสังวาลย์..."`
  - Gold: `[นางสังวาลย์ (PERSON)]` vs. Pred: `[นางสัง (PERSON)]` *(entity ends prematurely on first subword)*
- **Sentiment — Social-Media Character Typos & Food-Keyword Overconfidence:**
  - Input: `"เอๅจริงๆถ้ๅมันเปิดให้ใช้และถูกกฎหมๅยจริวคงกลัวจะเก็บภๅษียังไงรึป่ๅว"` *(keyboard typo `ๅ` for `า`)*
  - Gold: `neutral` vs. Pred: `positive` (`confidence: 0.7550`)
  - Input: `"หมูกระทะ ชาบู บุฟเฟต์ ฮอตพอต นี้คือชื่อลูกน้องมุก"` *(humorous list of food names)*
  - Gold: `neutral` vs. Pred: `positive` (`confidence: 0.9999`)
- **QA — Region Found, Boundary Imprecise (explains `23.4%` F1 vs. `8.7%` EM):**
  - Question: `"อันดับย่อยปลานกขุนทอง อยู่ในอันดับอะไร"`
  - Gold: `"อันดับปลากะพง"` vs. Pred: `"อันดับปลากะพง (Perciformes)"` *(captures extra parenthetical)*
  - Question: `"ปลาค้าวดำเป็นปลาน้ำจืดที่จัดอยู่วงศ์ของพันธุ์ปลาชนิดใด"`
  - Gold: `"วงศ์ปลาเนื้ออ่อน (Siluridae)"` vs. Pred: `"อยู่ในวงศ์ปลาเนื้ออ่อน (Siluridae)"` *(includes leading verb `"อยู่ใน"`)*
  - Question: `"ปลาค้าวดำมีชื่อเรียกทางวิทยาศาสตร์ว่าอย่างไร"`
  - Gold: `"ชื่อวิทยาศาสตร์: Wallagonia micropogon"` vs. Pred: `"ชื่อวิทยาศาสตร์: Wallagonia"` *(cuts off species epithet)*

### Planned Improvements

- **Self-Supervised MLM Pretraining:** Pretrain the 6-layer encoder with Masked Language Modeling on the full Thai Wikipedia dump (already wired in [`data/download_corpus.py`](data/download_corpus.py) with `[MASK]` token id `6` reserved) prior to multi-task supervised fine-tuning.
- **Per-Task Normalized Validation Checkpointing & NER CRF:** Replace raw validation loss summation with average normalized task F1/EM for `checkpoint_best` selection, and add a linear-chain CRF over `NERHead` to enforce valid BIO transitions.
- **Inference Optimization:** Export encoder + heads to ONNX / INT8 dynamic quantization to cut QA `p50` CPU latency below `30 ms`.

---

## Quickstart & API Usage

### 1. Installation

Dependencies are split by role:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Inference / API runtime only
pip install -r requirements.txt

# Development (tests + linter)
pip install -r requirements-dev.txt

# Training & dataset downloading
pip install -r requirements-train.txt
```

### 2. Run Tests & Linter

```bash
ruff check .
pytest -v
```

### 3. Training & Evaluation

```bash
# 1. Download NER, Sentiment, and QA datasets
python -m data.download --task all

# 2. Download Thai Wikipedia corpus & train 32k SentencePiece BPE tokenizer
python -m data.download_corpus --max_lines 2000000
python -m tokenizer.train_tokenizer --corpus data/corpus/thai_corpus.txt --output_dir tokenizer --vocab_size 32000

# 3. Train multi-task model (or use notebooks/train_colab.ipynb on Colab GPU)
python -m scripts.train --config configs/base_config.yaml --device auto

# 4. Evaluate and export metrics + error samples
python -m scripts.evaluate --model_dir ./outputs --checkpoint_name checkpoint_final --task all --save_errors 5 --output docs/eval_results.json

# 5. Benchmark parameter counts & CPU latency
python -m scripts.benchmark_inference --model_dir ./outputs --checkpoint_name checkpoint_final
```

### 4. Serve FastAPI Locally or via Docker

**Local Uvicorn:**

```bash
MODEL_DIR=./outputs CHECKPOINT_NAME=checkpoint_final uvicorn inference.api:app --host 0.0.0.0 --port 8000
```

**Production CPU Docker Container (non-root user + built-in `HEALTHCHECK`):**

```bash
docker build -t thai-nlp-toolkit:latest .

docker run -d --name thai-nlp-api \
  -p 8000:8000 \
  -v $(pwd)/outputs:/app/outputs:ro \
  -e MODEL_DIR=/app/outputs \
  -e CHECKPOINT_NAME=checkpoint_final \
  thai-nlp-toolkit:latest
```

### 5. `curl` Examples & Verified Responses

**Health Check (`GET /health`)**

```bash
curl -s http://localhost:8000/health
```

```json
{"status": "ok", "model_dir": "/app/outputs"}
```

**NER + Sentiment (`POST /predict`)**

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "text": "การบินไทยให้บริการดีมากประทับใจสุดๆที่เชียงใหม่",
    "tasks": ["ner", "sentiment"]
  }'
```

```json
{
  "ner": [
    {"token": "การ", "label": "B-ORGANIZATION"},
    {"token": "บิน", "label": "I-ORGANIZATION"},
    {"token": "ไทย", "label": "I-ORGANIZATION"},
    {"token": "ให้บริการ", "label": "O"},
    {"token": "ดีมาก", "label": "O"},
    {"token": "ประทับใจ", "label": "O"},
    {"token": "สุด", "label": "O"},
    {"token": "ๆ", "label": "O"},
    {"token": "ที่", "label": "O"},
    {"token": "เชียงใหม่", "label": "B-LOCATION"}
  ],
  "sentiment": {
    "label": "positive",
    "confidence": 0.9999,
    "scores": {"negative": 0.0001, "neutral": 0.0, "positive": 0.9999}
  },
  "qa": null
}
```

**Extractive QA (`POST /predict`, QA-only without `text`)**

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tasks": ["qa"],
    "question": "ประเทศไทยมีกี่จังหวัด?",
    "context": "ประเทศไทยแบ่งเขตการปกครองออกเป็น 76 จังหวัด และมีกรุงเทพมหานครเป็นเขตปกครองพิเศษ"
  }'
```

```json
{
  "ner": null,
  "sentiment": null,
  "qa": {
    "answer": "76",
    "start": 10,
    "end": 10,
    "confidence": 0.9931
  }
}
```

---

## Project Structure

```text
thai-nlp-toolkit/
├── .github/workflows/ci.yml       # Ruff lint + pytest on Python 3.11 & 3.12 (CPU PyTorch)
├── Dockerfile                     # Slim non-root CPU inference image with HEALTHCHECK
├── .dockerignore
├── pyproject.toml                 # Pytest & Ruff configuration
├── requirements.txt               # Core & FastAPI inference dependencies
├── requirements-train.txt         # Training & Hugging Face dataset dependencies
├── requirements-dev.txt           # Testing & linting dependencies (pytest, httpx, ruff)
├── configs/
│   ├── base_config.yaml           # Multi-task model & training hyperparameters
│   └── qa_finetune_config.yaml    # Two-phase QA head + top-layer fine-tuning config
├── data/
│   ├── download.py                # ThaiNER v2.2, Wisesight Sentiment, iApp QA downloader
│   ├── download_corpus.py         # Streaming Thai Wikipedia dump downloader
│   ├── datasets.py                # NERDataset, SentimentDataset, QADataset
│   └── collator.py                # Dynamic batch padding collator
├── docs/
│   ├── spec.md                    # Architecture & module design specification
│   └── eval_results.json          # Real test metrics, latency stats, and error samples
├── evaluation/
│   └── metrics.py                 # CoNLL entity F1, Macro-F1, SQuAD EM / Thai char-F1
├── inference/
│   ├── pipeline.py                # ThaiNLPModel & ThaiNLPPipeline
│   └── api.py                     # FastAPI service (/health, /tasks, /predict)
├── model/
│   ├── embedding.py               # TokenEmbedding + Sinusoidal PositionalEncoding
│   ├── attention.py               # MultiHeadSelfAttention (scaled dot-product)
│   ├── transformer_block.py       # Pre-Norm Transformer encoder block
│   ├── encoder.py                 # 6-layer ThaiTransformerEncoder
│   └── heads/                     # NERHead, SentimentHead, QAHead
├── notebooks/
│   └── train_colab.ipynb          # End-to-end Google Colab GPU training notebook
├── scripts/
│   ├── train.py                   # Multi-task training entry point
│   ├── finetune_qa.py             # QA-focused phase-2 fine-tuning entry point
│   ├── evaluate.py                # Test-set evaluator with --save_errors export
│   └── benchmark_inference.py     # Parameter counter & CPU p50/p95 latency benchmark
├── tests/                         # Unit, pipeline & FastAPI TestClient suites (25 tests)
├── tokenizer/
│   ├── preprocess.py              # Thai Unicode, ZWSP, digit, and tone normalization
│   ├── thai_tokenizer.py          # SentencePiece wrapper + QA pair encoding
│   └── train_tokenizer.py         # SentencePiece BPE trainer
└── training/
    ├── losses.py                  # Class-weighted NER + task-weighted MultiTaskLoss
    ├── optimizer.py               # AdamW (no bias/LayerNorm decay) + warmup scheduler
    └── trainer.py                 # Mixed-precision interleaved MultiTaskTrainer
```

See [docs/spec.md](docs/spec.md) for the original module design specification and [LICENSE](LICENSE) for licensing terms.
