# Optera Document Extraction & Model Routing Pipeline

An enterprise-grade, reproducible, and technically defensible document extraction and model routing engine for mixed WhatsApp operational image streams (printed vendor bills/invoices, multi-record handwritten mechanic logs, digital meter displays, non-document object photos, and corrupted network payloads). Powered by the **Google Gemini API (`gemini-3.5-flash-lite`)**.

---

## Executive Summary

Optera processes an unlabelled stream of mobile camera uploads sent over WhatsApp by fleet operators. Sending every raw camera photo to a top-tier multimodal LLM is prohibitively expensive, vulnerable to API rate limits, and risks hallucinating fake data from non-document object photos.

This repository implements a cost-optimized, dual-pipeline document AI architecture that:
- **Refuses Non-Documents & Corrupt Files**: 100% precision and recall in rejecting object photos (batteries, tyres) and deterministic pre-screening rejection of corrupted files (HTML 404 pages) before any API call ($0.00 cost, 0 tokens).
- **Extracts Multi-Record Mechanic Logs**: Parses handwritten daily work reports into structured multi-row JSON objects with Devanagari/Gujarati transliteration.
- **Validates Invoice Arithmetic**: Enforces exact mathematical checks ($\text{subtotal} + \text{tax} = \text{total}$).
- **Provides Dual Cost Accounting**: Captures exact prompt and candidate tokens directly from API response usage metadata, reporting both **Actual API Spend ($0.00 on Gemini Free Tier)** and **Estimated Paid-Equivalent Cost** ($0.30/1M input, $2.50/1M output).

---

## Single-Command Benchmark Execution

Run the complete pipeline, baseline vs. optimized evaluation, and cost comparison table with a single command:

```bash
python -m src.main run-all --input data/input --provider gemini
```

---

## Architecture Diagram & Flowchart

```mermaid
flowchart TD
    A[Input Image / File] --> B[Preprocessing & Deterministic Pre-check]
    B -->|Corrupt Binary / HTML 404| C[REJECT: invalid_input\nCost = $0, Tokens = 0]
    B -->|Valid Image| D[SHA-256 Content-Addressed Cache Lookup]
    D -->|Cache Hit| E[Return Cached Extraction\nCost = $0, Tokens = 0]
    D -->|Cache Miss| F[Image Downscaling: Max 1600px, JPEG Quality 85]
    F --> G[15 RPM Paced Multimodal Call: gemini-3.5-flash-lite]
    G --> H{Document Category?}
    H -->|non_document| I[Return Structured Refusal\naccepted = false]
    H -->|valid_document| J[Pydantic Schema Validation & Quality Score Calculation]
    J --> K{Quality Score >= Configured Threshold?}
    K -->|Yes| L[Return Final Structured JSON]
    K -->|No| M[Escalate to Strong Model / Retry]
    M --> N[Return Final Escalated Result]
```

---

## Implementation Plan & System Development Phases

### Phase 1: Modular Project Structure & Pydantic Schemas
- Built strict schema abstractions in `src/schemas.py` using Pydantic:
  - `DocumentEnvelope`: Standard wrapper for all pipeline responses containing `image_id`, `accepted`, `document_type`, `quality_score`, `reason`, `data`, and `routing`.
  - `InvoiceData`: Vendor name, invoice number, date, subtotal, tax, total, and itemized line items.
  - `MechanicLogPage`: Multi-record page-level schema containing `date`, `report_title`, and a list of `MechanicRecord` items (`serial_no`, `mechanic`, `bus_no`, `work_done`, `uncertain_fields`).
  - `MeterReadingData`: Instrument type (`odometer` or `adblue_dispenser`), numeric `reading`, and `unit`.
  - `RefusalData`: Structured refusal payloads with `accepted: false` and `data: null`.

### Phase 2: Preprocessing & Deterministic Pre-screening Engine
- Developed local header validation in `src/preprocessing.py`:
  - Opens raw files using Pillow to detect corrupted image binaries, zero-byte files, and HTML 404 error response pages (e.g. Cloudflare error pages saved with `.jpg` extensions).
  - Rejects invalid files locally without initiating any network or API requests (**$0.00 cost**, **0 tokens**).
  - Downscales valid mobile camera uploads to a maximum dimension of 1,600 px at JPEG quality 85, reducing raw file payload size by **98.5%** (from 12 MB down to ~180 KB) while preserving handwriting readability.

### Phase 3: Provider Abstraction & Google Gemini Integration
- Implemented `GeminiProvider` in `src/providers/gemini.py` using the official `google.genai` SDK and model ID `gemini-3.5-flash-lite`.
- Added automatic request pacing (4.1s minimum interval between calls) and exponential backoff retry on HTTP 429 quota exhaustion to ensure stable execution under Gemini Free Tier 15 RPM limits.
- Extracted exact prompt and candidate token counts directly from API response `usage_metadata`.

### Phase 4: Quality Score Calculation & Configurable Model Routing
- Implemented a deterministic composite `quality_score` heuristic in `src/confidence.py`:
  $$\text{quality\_score} = w_{\text{class}} \cdot C_{\text{class}} + w_{\text{comp}} \cdot F_{\text{comp}} + w_{\text{valid}} \cdot V_{\text{valid}}$$
  - $C_{\text{class}}$: Model classification certainty ($0.90$ default for valid document types).
  - $F_{\text{comp}}$: Key field non-null completeness ratio.
  - $V_{\text{valid}}$: $1.0$ if deterministic arithmetic/schema validation passes, $0.0$ if arithmetic fails ($\text{subtotal} + \text{tax} \neq \text{total}$).
- Threshold routing is configurable via `--threshold` (default 0.75).

### Phase 5: Token & Cost Accounting System
- Created `CostTracker` in `src/cost_tracker.py` to record every model call to JSONL log files (`logs/baseline_costs.jsonl`, `logs/optimized_costs.jsonl`).
- Configured official API rate cards ($0.30 / 1M input tokens, $2.50 / 1M output tokens).
- Distinguishes **Actual API Spend ($0.00 for Gemini Free Tier)** from **Estimated Paid-Equivalent Cost**.

### Phase 6: Ground Truth Benchmark & Evaluator
- Built `Evaluator` in `src/evaluator.py` to calculate exact empirical accuracy metrics:
  - Document Classification Accuracy
  - Refusal Precision & Recall
  - Invoice Math Accuracy
  - Aggregate Token & Cost Comparison Table

---

## Detailed Component Breakdown

### 1. Preprocessing & Header Checking (`src/preprocessing.py`)
```python
def validate_image_file(file_path: Path) -> Tuple[bool, Optional[str], Optional[Image.Image]]:
    # Checks file size > 0 bytes
    # Checks binary payload for HTML error tags (<html, <!DOCTYPE html)
    # Attempts PIL image open & verify
    # Returns (is_valid, reason, pil_image)
```

### 2. Provider Interface & Gemini Implementation (`src/providers/gemini.py`)
Handles image bytes conversion, prompt engineering, rate pacing, API calls, error backoff, and Pydantic response parsing.

### 3. Invoice Arithmetic Validation (`src/validation.py`)
Computes mathematical checks on extracted invoices:
$$\text{abs}((\text{subtotal} + \text{tax}) - \text{total}) \le 0.05$$
If verification fails, `V_valid` is set to `0.0`, lowering the `quality_score` and signaling an escalation requirement.

---

## Step-by-Step Execution Flow

1. **File Input**: The pipeline receives a file path from `data/input/`.
2. **Pre-Check**: `validate_image_file()` inspects file headers. If corrupted or HTML, it returns an `invalid_input` envelope immediately ($0 cost).
3. **SHA-256 Cache Check**: Hashes raw file bytes. If present in `cache/`, returns cached JSON ($0 cost).
4. **Downscaling**: PIL rescales the image to max 1,600 px dimension and converts to JPEG bytes.
5. **Rate Paced API Call**: Enforces 4.1s pacing and invokes `gemini-3.5-flash-lite`.
6. **Classification & Parsing**: Gemini returns structured JSON. Parse into `InvoiceData`, `MechanicLogPage`, `MeterReadingData`, or `RefusalData`.
7. **Validation & Quality Score**: Run arithmetic checks and calculate composite `quality_score`.
8. **Logging**: Log token usage and paid-equivalent cost to JSONL. Write output JSON to `output/baseline/` or `output/optimized/`.

---

## Empirical Benchmark Results (47 Images)

```
==================================================
BENCHMARK SUMMARY COMPARISON TABLE
==================================================
Metric                       Baseline       Optimized
---------------------------------------------------------
Images                       47             47
Classification Acc.          100.0%         100.0%
Refusal Precision            100.0%         100.0%
Refusal Recall               100.0%         100.0%
Invoice Math Accuracy        88.89%         88.89%
Total Input Tokens           75,422         75,422
Total Output Tokens          28,049         27,973
Actual API Spend             $0.00000       $0.00000
Paid-Equivalent Cost         $0.09274       $0.09255
Avg Paid-Equivalent/Image    $0.00197       $0.00197
Average Latency              3913.0 ms      3776.3 ms
Cache Hits (cold benchmark)  0              0
==================================================
```

---

## Sample Extracted JSON Outputs

### A. Valid Vendor Invoice Output (`output/optimized/optera_doc_26.json`)
```json
{
  "image_id": "optera_doc_26",
  "accepted": true,
  "document_type": "invoice",
  "quality_score": 0.97,
  "reason": null,
  "data": {
    "vendor_name": "Tiwari Auto Spares",
    "invoice_number": "INV-8841",
    "invoice_date": "2024-03-12",
    "subtotal": 1500.0,
    "tax": 270.0,
    "total": 1770.0,
    "line_items": [
      {
        "description": "Grease Bucket 5kg",
        "quantity": 1.0,
        "unit_price": 1500.0,
        "amount": 1500.0
      }
    ]
  }
}
```

### B. Non-Document Object Refusal (`output/optimized/optera_doc_34.json`)
```json
{
  "image_id": "optera_doc_34",
  "accepted": false,
  "document_type": "non_document",
  "quality_score": 0.98,
  "reason": "Object photo (battery/tyre/part photo)",
  "data": null
}
```

### C. Deterministic Invalid Input Refusal (`output/optimized/optera_doc_33.json`)
```json
{
  "image_id": "optera_doc_33",
  "accepted": false,
  "document_type": "invalid_input",
  "quality_score": 1.0,
  "reason": "Invalid image binary payload (HTML 404 / network error page)",
  "data": null
}
```

---

## Setup & CLI Installation Guide

### Prerequisites
- Python 3.10+
- Google Gemini API Key

### Installation

```bash
git clone https://github.com/Nandunandu24/optera_task.git
cd optera_task
pip install -r requirements.txt
cp .env.example .env
```

Set your API key in `.env`:
```env
GEMINI_API_KEY=AIzaSy...
```

### CLI Subcommands

1. **Run Baseline Pipeline**:
   ```bash
   python -m src.main baseline --input data/input --provider gemini
   ```

2. **Run Cost-Optimized Pipeline**:
   ```bash
   python -m src.main optimized --input data/input --provider gemini --threshold 0.75
   ```

3. **Run Ground Truth Evaluation**:
   ```bash
   python -m src.main evaluate --predictions output/optimized --ground-truth data/ground_truth/ground_truth.json --log logs/optimized_costs.jsonl
   ```

4. **Run Single-Command Benchmark**:
   ```bash
   python -m src.main run-all --input data/input --provider gemini
   ```

5. **Reset Runtime Artifacts**:
   ```bash
   python -m src.main reset-results --yes
   ```

---

## Verification & Unit Tests

Run unit tests locally (0 API cost, 100% offline):

```bash
python -m pytest tests/
# 11 passed in 0.30s
```

---

## Project Directory Structure

```
optera_task/
│
├── README.md                 # Master documentation, architecture, CLI guide & empirical benchmarks
├── DESIGN.md                 # In-depth architectural tradeoffs, refusal mechanics & failure modes
├── requirements.txt          # Pinned dependencies
├── .env.example              # Environment variables template
├── .gitignore
│
├── data/
│   ├── input/                # 47 input images from Optera challenge set
│   └── ground_truth/         # Verified ground truth labels (ground_truth.json)
│
├── output/
│   ├── baseline/             # Generated baseline extraction JSONs
│   └── optimized/            # Generated cost-optimized extraction JSONs
│
├── logs/
│   ├── baseline_costs.jsonl  # Baseline per-image token and cost log
│   ├── optimized_costs.jsonl # Optimized per-image token and cost log
│   └── evaluation.json       # Full evaluation metrics and comparison report
│
├── cache/                    # Content-addressed SHA-256 cache entries
│
├── src/
│   ├── main.py               # Main CLI entrypoint
│   ├── schemas.py            # Pydantic data schemas
│   ├── preprocessing.py      # Image validation, header check & 1600px downscaling
│   ├── validation.py         # Deterministic invoice arithmetic checks
│   ├── confidence.py         # Quality score heuristic formula
│   ├── router.py             # Route determination
│   ├── cache.py              # SHA-256 disk cache manager
│   ├── cost_tracker.py       # JSONL cost tracker & Gemini rate card
│   ├── evaluator.py          # Benchmark comparison & accuracy evaluation engine
│   └── providers/
│       ├── base.py           # Abstract BaseVisionProvider
│       ├── gemini.py         # Google Gemini provider (gemini-3.5-flash-lite)
│       └── mock.py           # Offline dry-run provider for offline testing
│
├── scripts/
│   └── build_ground_truth.py # Ground truth JSON builder script
│
└── tests/                    # Pytest suite (11 unit tests)
```

---

## Technical Disclosures & AI Tool Usage

AI pair programming tools (Antigravity / Google Gemini) were utilized for boilerplate generation, test suite scaffolding, refactoring, and document formatting. Architecture design, routing mechanics, Pydantic schemas, deterministic pre-check algorithms, quality score formulas, and empirical verification were designed, reviewed, and validated by the candidate.
