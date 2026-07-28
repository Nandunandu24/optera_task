"""
Main CLI Entrypoint for Optera Document Extraction Pipeline.
Supports Google Gemini API (gemini-3.5-flash-lite), baseline, optimized, evaluate, run-all, and reset-results.

Usage:
    python -m src.main reset-results --yes
    python -m src.main run-all --input data/smoke --provider gemini
    python -m src.main run-all --input data/input --provider gemini
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from src.providers.baseline import BaselineProvider
from src.providers.gemini import GeminiProvider
from src.providers.optimized import OptimizedProvider
from src.providers.mock import MockProvider
from src.cost_tracker import CostTracker
from src.evaluator import Evaluator

load_dotenv()


def reset_results(confirm: bool = False):
    """Safely resets generated runtime artifacts only. Never deletes input or ground_truth."""
    if not confirm:
        print("ERROR: Safety lock active. Pass '--yes' to confirm deleting runtime artifacts.", file=sys.stderr)
        sys.exit(1)

    dirs_to_clean = [Path("output"), Path("logs"), Path("cache")]
    deleted_paths = []

    for d in dirs_to_clean:
        if d.exists():
            for root, _, files in os.walk(d):
                for f in files:
                    p = Path(root) / f
                    deleted_paths.append(str(p))
            shutil.rmtree(d)

    # Re-create empty directories
    for d in dirs_to_clean:
        d.mkdir(parents=True, exist_ok=True)

    print("==================================================")
    print("RESET-RESULTS CLEANUP SUMMARY")
    print("==================================================")
    print(f"Total Runtime Artifacts Deleted: {len(deleted_paths)}")
    print("PRESERVED (SAFE):")
    print("  - data/input/ (Original Challenge Images)")
    print("  - data/ground_truth/ (Manually Reviewed Ground Truth)")
    print("  - .env, requirements.txt, source code, tests")
    print("==================================================\n")


def run_baseline(
    input_dir: Path,
    output_dir: Path,
    log_file: Path,
    max_files: int = 0,
    provider_type: str = "gemini"
):
    """Executes the Baseline Pipeline across target images."""
    if not input_dir.exists():
        print(f"Error: Input directory '{input_dir}' does not exist.", file=sys.stderr)
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    valid_extensions = {".jpg", ".jpeg", ".png", ".webp"}
    files = [p for p in sorted(input_dir.iterdir()) if p.is_file() and (p.suffix.lower() in valid_extensions or p.name.startswith("optera_doc_"))]

    if max_files > 0:
        files = files[:max_files]

    print(f"==================================================")
    print(f"RUNNING BASELINE PIPELINE")
    print(f"Provider        : {provider_type}")
    print(f"Input Directory : {input_dir}")
    print(f"Output Directory: {output_dir}")
    print(f"Log File        : {log_file}")
    print(f"Total Files     : {len(files)}")
    print(f"==================================================\n")

    if provider_type == "gemini":
        provider = GeminiProvider(model_name="gemini-3.5-flash-lite")
    elif provider_type == "mock":
        provider = MockProvider(model_name="mock-model")
    else:
        provider = BaselineProvider(model_name="gpt-4o")

    processed = 0
    accepted_count = 0
    refusal_count = 0
    total_input_tokens = 0
    total_output_tokens = 0
    total_paid_cost = 0.0
    total_latency = 0

    for file_path in files:
        image_id = file_path.stem
        print(f"Processing [{image_id}] ({file_path.name})... ", end="", flush=True)

        try:
            envelope, cost_record = provider.process_image(image_id, file_path)
        except Exception as e:
            print(f"ERROR ({str(e)})")
            continue

        out_json_path = output_dir / f"{image_id}.json"
        with open(out_json_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(envelope.model_dump(), indent=2))

        if cost_record:
            CostTracker.log_record(log_file, cost_record)
            total_input_tokens += cost_record.input_tokens
            total_output_tokens += cost_record.output_tokens
            total_paid_cost += cost_record.estimated_paid_equivalent_cost_usd
            total_latency += cost_record.latency_ms

        processed += 1
        if envelope.accepted:
            accepted_count += 1
            print(f"ACCEPTED ({envelope.document_type}) | Paid-Eq Cost: ${cost_record.estimated_paid_equivalent_cost_usd:.5f} | Latency: {cost_record.latency_ms}ms")
        else:
            refusal_count += 1
            print(f"REFUSED ({envelope.document_type}) | Rationale: {envelope.reason}")

    avg_paid_cost = (total_paid_cost / processed) if processed > 0 else 0.0
    avg_latency = (total_latency / processed) if processed > 0 else 0.0

    print("\n==================================================")
    print("BASELINE EXECUTION SUMMARY")
    print("==================================================")
    print(f"Processed Images          : {processed}")
    print(f"Accepted Documents        : {accepted_count}")
    print(f"Refused / Invalid         : {refusal_count}")
    print(f"Total Input Tokens        : {total_input_tokens:,}")
    print(f"Total Output Tokens       : {total_output_tokens:,}")
    print(f"Actual API Spend          : $0.00000 (Gemini Free Tier)")
    print(f"Paid-Equivalent Cost     : ${total_paid_cost:.5f}")
    print(f"Avg Paid-Equivalent/Image : ${avg_paid_cost:.5f}")
    print(f"Average Latency           : {avg_latency:.1f} ms")
    print("==================================================\n")


def run_optimized(
    input_dir: Path,
    output_dir: Path,
    log_file: Path,
    max_files: int = 0,
    provider_type: str = "gemini",
    quality_threshold: float = 0.75
):
    """Executes the Cost-Optimized Pipeline across target images."""
    if not input_dir.exists():
        print(f"Error: Input directory '{input_dir}' does not exist.", file=sys.stderr)
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    valid_extensions = {".jpg", ".jpeg", ".png", ".webp"}
    files = [p for p in sorted(input_dir.iterdir()) if p.is_file() and (p.suffix.lower() in valid_extensions or p.name.startswith("optera_doc_"))]

    if max_files > 0:
        files = files[:max_files]

    print(f"==================================================")
    print(f"RUNNING OPTIMIZED PIPELINE")
    print(f"Provider          : {provider_type}")
    print(f"Input Directory   : {input_dir}")
    print(f"Output Directory  : {output_dir}")
    print(f"Log File          : {log_file}")
    print(f"Quality Threshold : {quality_threshold}")
    print(f"Total Files       : {len(files)}")
    print(f"==================================================\n")

    provider = OptimizedProvider(
        model_name="gemini-3.5-flash-lite",
        quality_threshold=quality_threshold,
        provider_type=provider_type
    )

    processed = 0
    accepted_count = 0
    refusal_count = 0
    total_input_tokens = 0
    total_output_tokens = 0
    total_paid_cost = 0.0
    total_latency = 0

    for file_path in files:
        image_id = file_path.stem
        print(f"Processing [{image_id}] ({file_path.name})... ", end="", flush=True)

        try:
            envelope, cost_record = provider.process_image(image_id, file_path)
        except Exception as e:
            print(f"ERROR ({str(e)})")
            continue

        out_json_path = output_dir / f"{image_id}.json"
        with open(out_json_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(envelope.model_dump(), indent=2))

        if cost_record:
            CostTracker.log_record(log_file, cost_record)
            total_input_tokens += cost_record.input_tokens
            total_output_tokens += cost_record.output_tokens
            total_paid_cost += cost_record.estimated_paid_equivalent_cost_usd
            total_latency += cost_record.latency_ms

        processed += 1
        route_info = f"{envelope.routing.initial_model}->{envelope.routing.final_model}" if envelope.routing.fallback_used else envelope.routing.final_model
        if envelope.accepted:
            accepted_count += 1
            print(f"ACCEPTED ({envelope.document_type}) | Model: {route_info} | Q-Score: {envelope.quality_score:.2f} | Paid-Eq Cost: ${cost_record.estimated_paid_equivalent_cost_usd:.5f}")
        else:
            refusal_count += 1
            print(f"REFUSED ({envelope.document_type}) | Rationale: {envelope.reason}")

    avg_paid_cost = (total_paid_cost / processed) if processed > 0 else 0.0
    avg_latency = (total_latency / processed) if processed > 0 else 0.0

    print("\n==================================================")
    print("OPTIMIZED EXECUTION SUMMARY")
    print("==================================================")
    print(f"Processed Images          : {processed}")
    print(f"Accepted Documents        : {accepted_count}")
    print(f"Refused / Invalid         : {refusal_count}")
    print(f"Total Input Tokens        : {total_input_tokens:,}")
    print(f"Total Output Tokens       : {total_output_tokens:,}")
    print(f"Actual API Spend          : $0.00000 (Gemini Free Tier)")
    print(f"Paid-Equivalent Cost     : ${total_paid_cost:.5f}")
    print(f"Avg Paid-Equivalent/Image : ${avg_paid_cost:.5f}")
    print(f"Average Latency           : {avg_latency:.1f} ms")
    print("==================================================\n")


def run_evaluation(pred_dir: Path, ground_truth_file: Path, log_file: Path):
    """Runs ground truth comparison evaluation."""
    evaluator = Evaluator(ground_truth_file=ground_truth_file)
    metrics = evaluator.evaluate_pipeline(pred_dir, log_file)
    print(json.dumps(metrics, indent=2))


def run_all(input_dir: Path, provider_type: str = "gemini"):
    """Runs baseline, optimized pipeline, evaluates both against ground truth, and outputs comparison table."""
    base_out = Path("output/baseline")
    opt_out = Path("output/optimized")
    base_log = Path("logs/baseline_costs.jsonl")
    opt_log = Path("logs/optimized_costs.jsonl")
    gt_file = Path("data/ground_truth/ground_truth.json")
    eval_json_path = Path("logs/evaluation.json")

    for lf in [base_log, opt_log]:
        if lf.exists():
            lf.unlink()

    run_baseline(input_dir, base_out, base_log, provider_type=provider_type)
    run_optimized(input_dir, opt_out, opt_log, provider_type=provider_type)

    evaluator = Evaluator(ground_truth_file=gt_file)

    base_metrics = evaluator.evaluate_pipeline(base_out, base_log)
    opt_metrics = evaluator.evaluate_pipeline(opt_out, opt_log)

    comp_table = evaluator.generate_comparison_table(base_metrics, opt_metrics)

    eval_report = {
        "baseline": base_metrics,
        "optimized": opt_metrics,
        "comparison_table": comp_table
    }

    eval_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(eval_json_path, "w", encoding="utf-8") as f:
        json.dump(eval_report, f, indent=2)

    print("\n==================================================")
    print("BENCHMARK SUMMARY COMPARISON TABLE")
    print("==================================================")
    print(comp_table)
    print("==================================================")
    print(f"Full benchmark report written to: {eval_json_path}\n")


def main():
    parser = argparse.ArgumentParser(description="Optera Document Extraction Pipeline CLI (Google Gemini API)")
    subparsers = parser.add_subparsers(dest="command", help="Pipeline command to execute")

    # Reset results command
    r_reset = subparsers.add_parser("reset-results", help="Safely clean runtime artifacts (output, logs, cache)")
    r_reset.add_argument("--yes", action="store_true", help="Confirm deletion of runtime artifacts")

    # Baseline command
    b_parser = subparsers.add_parser("baseline", help="Run Naive Baseline Pipeline")
    b_parser.add_argument("--input", type=Path, default=Path("data/input"), help="Directory with input images")
    b_parser.add_argument("--output", type=Path, default=Path("output/baseline"), help="Output directory")
    b_parser.add_argument("--log", type=Path, default=Path("logs/baseline_costs.jsonl"), help="Log file path")
    b_parser.add_argument("--max-files", type=int, default=0, help="Max files to process")
    b_parser.add_argument("--provider", type=str, default="gemini", choices=["gemini", "mock", "openai"], help="Provider type")

    # Optimized command
    o_parser = subparsers.add_parser("optimized", help="Run Cost-Optimized Pipeline")
    o_parser.add_argument("--input", type=Path, default=Path("data/input"), help="Directory with input images")
    o_parser.add_argument("--output", type=Path, default=Path("output/optimized"), help="Output directory")
    o_parser.add_argument("--log", type=Path, default=Path("logs/optimized_costs.jsonl"), help="Log file path")
    o_parser.add_argument("--max-files", type=int, default=0, help="Max files to process")
    o_parser.add_argument("--threshold", type=float, default=0.75, help="Escalation quality threshold")
    o_parser.add_argument("--provider", type=str, default="gemini", choices=["gemini", "mock", "openai"], help="Provider type")

    # Evaluate command
    e_parser = subparsers.add_parser("evaluate", help="Evaluate predictions against ground truth")
    e_parser.add_argument("--predictions", type=Path, default=Path("output/optimized"), help="Predictions directory")
    e_parser.add_argument("--ground-truth", type=Path, default=Path("data/ground_truth/ground_truth.json"), help="Ground truth file path")
    e_parser.add_argument("--log", type=Path, default=Path("logs/optimized_costs.jsonl"), help="Log file path")

    # Run-all command
    r_parser = subparsers.add_parser("run-all", help="Run Baseline + Optimized + Evaluation")
    r_parser.add_argument("--input", type=Path, default=Path("data/input"), help="Directory with input images")
    r_parser.add_argument("--provider", type=str, default="gemini", choices=["gemini", "mock", "openai"], help="Provider type")

    args = parser.parse_args()

    if args.command == "reset-results":
        reset_results(confirm=args.yes)
    elif args.command == "baseline":
        run_baseline(args.input, args.output, args.log, args.max_files, args.provider)
    elif args.command == "optimized":
        run_optimized(args.input, args.output, args.log, args.max_files, args.provider, args.threshold)
    elif args.command == "evaluate":
        run_evaluation(args.predictions, args.ground_truth, args.log)
    elif args.command == "run-all":
        run_all(args.input, args.provider)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
