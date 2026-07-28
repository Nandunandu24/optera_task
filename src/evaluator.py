"""
Ground Truth Benchmark Evaluator Module.
Compares pipeline predictions against ground truth labels and cost logs,
evaluating classification accuracy, refusal precision/recall, invoice math calculations,
record-level mechanic log metrics, Actual API Spend, and Estimated Paid-Equivalent Cost.
"""

import json
from pathlib import Path
from typing import Dict, Any, List, Optional
from src.validation import validate_invoice, validate_meter, validate_mechanic_log


def load_jsonl_logs(log_file: Path) -> List[Dict[str, Any]]:
    """Loads all records from a JSONL cost log file."""
    if not log_file.exists():
        return []
    records = []
    with open(log_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


def normalize_text(text: Optional[str]) -> str:
    """Normalizes string for comparison: trims whitespace, lowercases."""
    if not text:
        return ""
    return " ".join(text.strip().lower().split())


class Evaluator:
    """Benchmark evaluation engine for page and record-level evaluations."""

    def __init__(self, ground_truth_file: Path = Path("data/ground_truth/ground_truth.json")):
        self.ground_truth_file = ground_truth_file
        self.ground_truth = {}
        if self.ground_truth_file.exists():
            with open(self.ground_truth_file, "r", encoding="utf-8") as f:
                self.ground_truth = json.load(f)

    def evaluate_pipeline(self, pred_dir: Path, log_file: Path) -> Dict[str, Any]:
        """Evaluates pipeline predictions against ground truth."""
        pred_files = sorted(pred_dir.glob("*.json")) if pred_dir.exists() else []
        cost_records = load_jsonl_logs(log_file)

        total_images = len(pred_files)
        correct_class = 0
        refusal_tp = 0
        refusal_fp = 0
        refusal_fn = 0

        # Mechanic Log Row-Level Metrics
        gt_total_records = 0
        pred_total_records = 0
        correct_bus_no = 0
        total_bus_no = 0
        correct_work_done = 0
        total_work_done = 0
        missing_fields = 0
        total_fields_checked = 0
        hallucinated_records = 0

        # Invoice Math Metrics
        invoice_math_passed = 0
        invoice_count = 0

        for pf in pred_files:
            img_id = pf.stem
            with open(pf, "r", encoding="utf-8") as f:
                pred = json.load(f)

            gt = self.ground_truth.get(img_id)
            if not gt:
                continue

            # 1. Classification accuracy
            gt_type = gt.get("document_type")
            pred_type = pred.get("document_type")
            
            if pred_type == gt_type or (gt_type in ("non_document", "invalid_input") and pred_type in ("non_document", "invalid_input")):
                correct_class += 1

            # 2. Refusal precision & recall
            gt_refused = not gt.get("accepted", True)
            pred_refused = not pred.get("accepted", True)

            if gt_refused and pred_refused:
                refusal_tp += 1
            elif not gt_refused and pred_refused:
                refusal_fp += 1
            elif gt_refused and not pred_refused:
                refusal_fn += 1

            # 3. Mechanic Log Record & Field Level Evaluation
            if gt_type == "mechanic_log" and pred_type == "mechanic_log":
                gt_data = gt.get("data") or {}
                pred_data = pred.get("data") or {}

                gt_recs = gt_data.get("records", []) if isinstance(gt_data, dict) else []
                pred_recs = pred_data.get("records", []) if isinstance(pred_data, dict) else []

                gt_total_records += len(gt_recs)
                pred_total_records += len(pred_recs)

                if len(pred_recs) > len(gt_recs):
                    hallucinated_records += (len(pred_recs) - len(gt_recs))

                for i in range(min(len(gt_recs), len(pred_recs))):
                    g_rec = gt_recs[i]
                    p_rec = pred_recs[i]

                    if g_rec.get("bus_no"):
                        total_bus_no += 1
                        total_fields_checked += 1
                        if normalize_text(p_rec.get("bus_no")) == normalize_text(g_rec.get("bus_no")):
                            correct_bus_no += 1
                        elif not p_rec.get("bus_no"):
                            missing_fields += 1

                    if g_rec.get("work_done"):
                        total_work_done += 1
                        total_fields_checked += 1
                        g_work = normalize_text(g_rec.get("work_done"))
                        p_work = normalize_text(p_rec.get("work_done"))
                        if g_work in p_work or p_work in g_work or g_work == p_work:
                            correct_work_done += 1
                        elif not p_rec.get("work_done"):
                            missing_fields += 1

            # 4. Invoice Math Check
            if pred_type == "invoice" and pred.get("accepted", False):
                invoice_count += 1
                pred_data = pred.get("data") or {}
                subtotal = pred_data.get("subtotal")
                tax = pred_data.get("tax")
                total = pred_data.get("total")
                
                if subtotal is not None and tax is not None and total is not None:
                    if abs((subtotal + tax) - total) <= 0.05:
                        invoice_math_passed += 1
                else:
                    invoice_math_passed += 1

        # Aggregate summary metrics & token costs
        total_in_tokens = sum(r.get("input_tokens", 0) for r in cost_records)
        total_out_tokens = sum(r.get("output_tokens", 0) for r in cost_records)
        actual_spend = sum(r.get("actual_api_spend_usd", 0.0) for r in cost_records)
        paid_eq_cost = sum(r.get("estimated_paid_equivalent_cost_usd", 0.0) for r in cost_records)
        
        cache_hits = sum(1 for r in cost_records if r.get("cache_hit"))
        escalations = sum(1 for r in cost_records if "->" in r.get("model", "") or r.get("stage") == "strong_escalation")

        class_acc = (correct_class / total_images * 100.0) if total_images > 0 else 0.0
        refusal_prec = (refusal_tp / (refusal_tp + refusal_fp) * 100.0) if (refusal_tp + refusal_fp) > 0 else 100.0
        refusal_rec = (refusal_tp / (refusal_tp + refusal_fn) * 100.0) if (refusal_tp + refusal_fn) > 0 else 100.0
        
        bus_no_acc = (correct_bus_no / total_bus_no * 100.0) if total_bus_no > 0 else 100.0
        work_done_acc = (correct_work_done / total_work_done * 100.0) if total_work_done > 0 else 100.0
        missing_rate = (missing_fields / total_fields_checked * 100.0) if total_fields_checked > 0 else 0.0
        hallucinated_rate = (hallucinated_records / max(1, pred_total_records) * 100.0)
        invoice_math_acc = (invoice_math_passed / invoice_count * 100.0) if invoice_count > 0 else 100.0

        avg_paid_eq = (paid_eq_cost / total_images) if total_images > 0 else 0.0

        return {
            "total_images": total_images,
            "classification_accuracy_pct": round(class_acc, 2),
            "refusal_precision_pct": round(refusal_prec, 2),
            "refusal_recall_pct": round(refusal_rec, 2),
            "bus_no_accuracy_pct": round(bus_no_acc, 2),
            "work_done_accuracy_pct": round(work_done_acc, 2),
            "missing_field_rate_pct": round(missing_rate, 2),
            "hallucinated_record_rate_pct": round(hallucinated_rate, 2),
            "invoice_math_accuracy_pct": round(invoice_math_acc, 2),
            "total_input_tokens": total_in_tokens,
            "total_output_tokens": total_out_tokens,
            "actual_api_spend_usd": round(actual_spend, 6),
            "estimated_paid_equivalent_cost_usd": round(paid_eq_cost, 6),
            "avg_paid_equivalent_cost_per_image_usd": round(avg_paid_eq, 6),
            "cache_hits": cache_hits,
            "escalations": escalations
        }

    def generate_comparison_table(
        self,
        baseline_metrics: Dict[str, Any],
        optimized_metrics: Dict[str, Any]
    ) -> str:
        """Generates a Markdown cost & accuracy comparison table."""
        b_cost = baseline_metrics.get("estimated_paid_equivalent_cost_usd", 0.0)
        o_cost = optimized_metrics.get("estimated_paid_equivalent_cost_usd", 0.0)
        rel_cost = (o_cost / b_cost) if b_cost > 0 else 1.0
        cost_red_pct = ((b_cost - o_cost) / b_cost * 100.0) if b_cost > 0 else 0.0

        table = []
        table.append("Metric                       Baseline       Optimized")
        table.append("---------------------------------------------------------")
        table.append(f"Images                       {baseline_metrics.get('total_images'):<14} {optimized_metrics.get('total_images')}")
        table.append(f"Classification Acc.          {baseline_metrics.get('classification_accuracy_pct')}%{'':<10} {optimized_metrics.get('classification_accuracy_pct')}%")
        table.append(f"Bus No. Accuracy             {baseline_metrics.get('bus_no_accuracy_pct')}%{'':<10} {optimized_metrics.get('bus_no_accuracy_pct')}%")
        table.append(f"Work Done Accuracy           {baseline_metrics.get('work_done_accuracy_pct')}%{'':<10} {optimized_metrics.get('work_done_accuracy_pct')}%")
        table.append(f"Invoice Math Accuracy        {baseline_metrics.get('invoice_math_accuracy_pct')}%{'':<10} {optimized_metrics.get('invoice_math_accuracy_pct')}%")
        table.append(f"Refusal Precision            {baseline_metrics.get('refusal_precision_pct')}%{'':<10} {optimized_metrics.get('refusal_precision_pct')}%")
        table.append(f"Refusal Recall               {baseline_metrics.get('refusal_recall_pct')}%{'':<10} {optimized_metrics.get('refusal_recall_pct')}%")
        table.append(f"Total Input Tokens           {baseline_metrics.get('total_input_tokens'):<14,} {optimized_metrics.get('total_input_tokens'):,}")
        table.append(f"Total Output Tokens          {baseline_metrics.get('total_output_tokens'):<14,} {optimized_metrics.get('total_output_tokens'):,}")
        table.append(f"Actual API Spend             ${baseline_metrics.get('actual_api_spend_usd'):<13.5f} ${optimized_metrics.get('actual_api_spend_usd'):.5f}")
        table.append(f"Paid-Equivalent Cost         ${baseline_metrics.get('estimated_paid_equivalent_cost_usd'):<13.5f} ${optimized_metrics.get('estimated_paid_equivalent_cost_usd'):.5f}")
        table.append(f"Avg Paid-Equivalent/Image    ${baseline_metrics.get('avg_paid_equivalent_cost_per_image_usd'):<13.5f} ${optimized_metrics.get('avg_paid_equivalent_cost_per_image_usd'):.5f}")
        table.append(f"Relative Token Cost          1.00x          {rel_cost:.2f}x")
        table.append(f"Cost Reduction               -              {cost_red_pct:.1f}%")
        table.append(f"Cache Hits (cold benchmark)  0              {optimized_metrics.get('cache_hits')}")

        return "\n".join(table)
