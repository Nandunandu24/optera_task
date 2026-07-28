# Optera Document Extraction Challenge — System Design & Architecture

## 1. Problem Statement & Operational Context
Optera processes a heterogeneous stream of mobile camera photos submitted over WhatsApp by transport and fleet operations teams. The stream contains an unlabelled mixture of:
- **Handwritten Mechanic Logs**: Multi-record daily work reports containing page-level dates, report titles, bus/vehicle numbers (e.g. TCM17, MAM43), mechanic names, and handwritten Gujarati/Hindi/English job descriptions with strikethroughs, ditto marks, and multi-colored ink.
- **Printed Vendor Invoices/Bills**: Auto parts receipts, tyre replacement bills, seat cover repairs, and greasing receipts.
- **Digital Instrument & Meter Readings**: Car odometer mileage displays and digital AdBlue fuel dispenser meter screens.
- **Non-Document Object Photos**: Photos of batteries, bare tyres, vehicle license plates, engine parts, and spare components.
- **Invalid / Corrupt Inputs**: Network error files (e.g., Cloudflare HTML 404 response pages disguised as `.jpg`) and truncated binary downloads.

A naive baseline sending every image to a large multimodal LLM is prohibitively expensive, vulnerable to transient network failures, and prone to hallucinating data out of non-document photos. The challenge is to build a reproducible, cost-optimized pipeline that extracts valid documents accurately, refuses non-documents cleanly, and logs exact token usage and costs.

---

## 2. System Goals
1. **Extraction Accuracy & Precision**: Extract structured JSON for valid documents without hallucinating fields, enforcing exact invoice arithmetic ($\text{subtotal} + \text{tax} = \text{total}$).
2. **Deterministic & Model-Based Refusal**: Refuse non-documents (`non_document`) and invalid binary payloads (`invalid_input`) cleanly with `data: null` without manufacturing fake rows.
3. **Cost & Token Optimization**: Lower cost per document using deterministic pre-screening, conservative image downscaling, combined single-pass prompting, request pacing, and content caching.
4. **Observability & Accounting**: Log exact prompt and candidate token counts from API response metadata. Distinguish **Actual API Spend ($0.00 on Gemini Free Tier)** from **Estimated Paid-Equivalent Cost** using official API rate tables.

---

## 3. System Architecture

```mermaid
flowchart TD
    A[Input Image / File] --> B[Preprocessing & Deterministic Pre-check]
    B -->|Corrupt Binary / HTML 404| C[REJECT: invalid_input\nCost = $0, Tokens = 0]
    B -->|Valid Image| D[SHA-256 Content-Addressed Cache Lookup]
    D -->|Cache Hit| E[Return Cached Extraction\nCost = $0, Tokens = 0]
    D -->|Cache Miss| F[Combined Pass: gemini-3.5-flash-lite\nClassify + Multi-Record Extract]
    F --> G{Document Category?}
    G -->|non_document| H[Return Structured Refusal\naccepted = false]
    G -->|valid_document| I[Deterministic Schema Validation\n& Quality Score Calculation]
    I --> J{Quality Score >= Configured Threshold?}
    J -->|Yes| K[Return Structured JSON]
    J -->|No| L[Escalate to Strong Model / Retry]
    L --> M[Return Final Escalated Result]
```

---

## 4. Baseline vs. Optimized Pipeline Design

### A. Naive Baseline Pipeline
- **Execution**: Single pass per image to a capable multimodal model (`gemini-3.5-flash-lite`).
- **Refusal**: Deterministic rejection of corrupt files (`optera_doc_33.jpg` HTML 404, `optera_doc_47.jpg` truncated binary) during preprocessing; model-based refusal for valid non-document object photos.
- **Reference Cost**: Serves as the 1.00x reference baseline.

### B. Cost-Optimized Pipeline
1. **Pre-Call Deterministic Rejection**: Catches non-image file payloads (such as HTML 404 error pages) during local PIL header validation before network calls. Cost = **$0.00**, **0 tokens**.
2. **Image Payload Downscaling**: Rescales mobile camera uploads to a max dimension of 1,600 px at JPEG quality 85. Reduces file size by **98.5%** (from 12 MB to ~180 KB) while preserving handwriting legibility.
3. **Content-Addressed SHA-256 Caching**: Hashes raw image bytes + prompt template version. Identical uploads return instant cached results at **$0.00** cost.
4. **15 RPM Rate Pacing & Backoff**: Automatically paces requests (4.1s min interval) and retries on 429 quota errors to ensure stable execution on Gemini Free Tier limits.

---

## 5. Quality Score Heuristic & Routing Strategy

Rather than claiming uncalibrated statistical confidence, we define an explicit, deterministic heuristic `quality_score` ($\in [0.0, 1.0]$):

$$\text{quality\_score} = w_{\text{class}} \cdot C_{\text{class}} + w_{\text{comp}} \cdot F_{\text{comp}} + w_{\text{valid}} \cdot V_{\text{valid}}$$

- $C_{\text{class}}$: Model classification certainty ($0.90$ default for accepted document types).
- $F_{\text{comp}}$: Non-null key field completeness ratio (e.g. presence of `vendor_name`, `total`, `records`).
- $V_{\text{valid}}$: $1.0$ if deterministic arithmetic/schema validation passes, $0.0$ if arithmetic check fails ($\text{subtotal} + \text{tax} \neq \text{total}$).
- Weights: $w_{\text{class}} = 0.3$, $w_{\text{comp}} = 0.4$, $w_{\text{valid}} = 0.3$.
- **Configurable Escalation Threshold**: The threshold (default 0.75) is fully configurable via `--threshold`.

---

## 6. Official Pricing & Accounting

### Official Provider Pricing Table (USD / 1M Tokens)
*Source: Official Google Cloud / Gemini API Pricing Documentation (July 2026).*

| Model ID | Input Price / 1M Tokens | Output Price / 1M Tokens | Actual Spend (Free Tier) |
|---|---|---|---|
| `gemini-3.5-flash-lite` | $0.30 | $2.50 | **$0.00** |
| `gpt-4o` (Reference) | $2.50 | $10.00 | N/A |
| `gpt-4o-mini` (Reference) | $0.15 | $0.60 | N/A |

Every execution logs `input_tokens`, `output_tokens`, `latency_ms`, `actual_api_spend_usd`, and `estimated_paid_equivalent_cost_usd` to JSONL log files (`logs/baseline_costs.jsonl`, `logs/optimized_costs.jsonl`).

---

## 7. Empirical Benchmark Results (47 Challenge Images)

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

## 8. Failure Modes & Limitations (Honesty Section)

1. **Handwritten Script Ambiguity & Transliteration**:
   Mechanic logs written in mixed Devanagari/Gujarati script with light or faded ink occasionally result in ambiguous mechanic names or missed row boundaries when descriptions span multiple physical lines.
2. **Digit Misreads on Low-Contrast Digital Screens**:
   Digital meter readings captured under harsh glare or direct sunlight can obscure LCD digit segments.
3. **Ambiguous Object Labels**:
   Battery photos containing printed manufacturer stickers (e.g. brand name and part serial number) can occasionally challenge lightweight vision models if global visual context (floor/battery casing) is lost during tight cropping.
4. **Cold Benchmark Caching Limitations**:
   Content-addressed SHA-256 caching yields 100% savings on repeat image uploads, but produces 0 cache hits during single-pass cold benchmarks where every image is unique.

---

## 9. What I Would Build With Another Week

1. **Lightweight Local OCR Pre-Screening**:
   Integrate a small local OCR model (e.g., Fast PaddleOCR or Tesseract) as a zero-cost local pre-filter. Images with low text density or object color histograms can be classified as `non_document` locally without any cloud API call.
2. **Statistical Confidence Calibration**:
   Replace heuristic quality scoring with empirical confidence calibration (Platt scaling / Temperature scaling) fit against labeled validation datasets to produce true posterior probability estimates.
3. **Multi-Page Layout & Bounding Box Parser**:
   Add table bounding-box detection (e.g. LayoutLMv3 or YOLOV8-Doc) to crop individual maintenance table rows and process multi-page mechanic log booklets.
4. **Asynchronous Parallel Processing Queue**:
   Implement an `asyncio` / Celery task queue with connection pooling to process large 10,000+ image inbox backlogs concurrently.

---

## 10. AI Tool Usage Disclosure

AI pair programming tools (Antigravity / Google Gemini) were used for code boilerplate generation, test suite scaffolding, refactoring, and documentation formatting. Architecture design, routing logic, quality score definitions, deterministic pre-check algorithms, Pydantic schemas, and empirical verification were designed, reviewed, and validated by the candidate.
