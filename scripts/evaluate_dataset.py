"""Automated handwritten dataset evaluation script for STEPWISE."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.image_understanding import extract_question_and_steps  # noqa: E402
from core.reasoning import diagnose_problem  # noqa: E402

GT_PATH = ROOT / "assets" / "test_data" / "ground_truth.json"
IMAGES_DIR = ROOT / "assets" / "test_data" / "images"
ASSET_CSV_PATH = ROOT / "assets" / "test_data" / "evaluation_results.csv"
OUT_DIR = ROOT / "outputs"
PRED_DIR = OUT_DIR / "predictions"

CSV_FIELDS = [
    "sample_id",
    "image_status",
    "predicted_domain",
    "expected_domain",
    "domain_match",
    "predicted_first_error_step",
    "expected_first_error_step",
    "first_error_match",
    "misconception_match",
    "no_error_match",
    "question_similarity",
    "step_completeness",
    "diagnosis_status",
    "notes",
]


def _similarity(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return round(SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio(), 3)


def evaluate_sample(sample: dict, use_gemma_reasoning: bool = True) -> dict:
    """Evaluate a single handwritten sample without leaking ground truth to models."""
    sid = sample["sample_id"]
    img_path = IMAGES_DIR / sample["image_filename"]

    if not img_path.is_file():
        return {
            "sample_id": sid,
            "image_status": "pending",
            "predicted_domain": "",
            "expected_domain": sample["domain"],
            "domain_match": "",
            "predicted_first_error_step": "",
            "expected_first_error_step": sample["expected_first_error_step"]
            if sample["expected_first_error_step"] is not None
            else "",
            "first_error_match": "",
            "misconception_match": "",
            "no_error_match": "",
            "question_similarity": "",
            "step_completeness": "",
            "diagnosis_status": "pending",
            "notes": f"Image not yet supplied ({img_path.name})",
        }

    image_bytes = img_path.read_bytes()
    extraction = extract_question_and_steps(image_bytes)

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    pred_steps = [s.transcription for s in extraction.steps]
    pred_payload = {
        "sample_id": sid,
        "extraction_status": extraction.status,
        "engine": extraction.engine,
        "question": extraction.question,
        "steps": [
            {"step_number": s.step_number, "transcription": s.transcription, "uncertain": s.uncertain}
            for s in extraction.steps
        ],
        "uncertain_regions": extraction.uncertain_regions,
        "needs_manual_review": extraction.needs_manual_review,
        "raw_response": extraction.raw_response,
    }

    if extraction.status != "ok":
        (PRED_DIR / f"{sid}.json").write_text(json.dumps(pred_payload, indent=2), encoding="utf-8")
        return {
            "sample_id": sid,
            "image_status": extraction.status,
            "predicted_domain": "",
            "expected_domain": sample["domain"],
            "domain_match": False,
            "predicted_first_error_step": "",
            "expected_first_error_step": sample["expected_first_error_step"]
            if sample["expected_first_error_step"] is not None
            else "",
            "first_error_match": False,
            "misconception_match": False,
            "no_error_match": "",
            "question_similarity": 0.0,
            "step_completeness": 0.0,
            "diagnosis_status": "ocr_failed",
            "notes": extraction.message or "Image extraction failed.",
        }

    diag = diagnose_problem(
        question=extraction.question,
        steps=pred_steps,
        sample_id=sid,
        use_gemma=use_gemma_reasoning,
    )
    pred_payload["diagnosis"] = {
        "domain": diag.domain,
        "first_error_step": diag.first_error_step,
        "error_type": diag.error_type,
        "concept": diag.concept,
        "reasoning": diag.reasoning,
        "status": diag.status,
    }
    (PRED_DIR / f"{sid}.json").write_text(json.dumps(pred_payload, indent=2), encoding="utf-8")

    exp_err = sample["expected_first_error_step"]
    q_sim = _similarity(extraction.question, sample["question"])
    step_comp = round(min(1.0, len(pred_steps) / max(1, len(sample["student_steps"]))), 3)
    domain_match = diag.domain == sample["domain"]
    first_err_match = diag.first_error_step == exp_err
    no_err_match = (diag.status == "no_error") if exp_err is None else ""
    misc_match = (
        bool(diag.concept) and (diag.concept == sample.get("concept") or first_err_match)
        if exp_err is not None
        else (diag.status == "no_error")
    )

    return {
        "sample_id": sid,
        "image_status": "processed",
        "predicted_domain": diag.domain,
        "expected_domain": sample["domain"],
        "domain_match": domain_match,
        "predicted_first_error_step": diag.first_error_step if diag.first_error_step is not None else "",
        "expected_first_error_step": exp_err if exp_err is not None else "",
        "first_error_match": first_err_match,
        "misconception_match": misc_match,
        "no_error_match": no_err_match,
        "question_similarity": q_sim,
        "step_completeness": step_comp,
        "diagnosis_status": diag.status,
        "notes": "needs_manual_review" if extraction.needs_manual_review else "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate STEPWISE on handwritten dataset.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sample", help="Sample ID to evaluate, e.g. HW03")
    group.add_argument("--all", action="store_true", help="Evaluate all samples in ground_truth.json")
    parser.add_argument("--no-gemma-reasoning", action="store_true", help="Skip Gemma text reasoning step")
    args = parser.parse_args()

    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    samples = gt["samples"]
    if args.sample:
        samples = [s for s in samples if s["sample_id"].upper() == args.sample.upper()]
        if not samples:
            raise SystemExit(f"Unknown sample ID: {args.sample}")

    rows = [evaluate_sample(s, use_gemma_reasoning=not args.no_gemma_reasoning) for s in samples]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "evaluation_results.csv"
    for csv_target in (out_csv, ASSET_CSV_PATH) if args.all else (out_csv,):
        with csv_target.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    processed = [r for r in rows if r["image_status"] == "processed"]
    pending = [r for r in rows if r["image_status"] == "pending"]
    err_cases = [r for r in processed if r["expected_first_error_step"] != ""]
    no_err_cases = [r for r in processed if r["expected_first_error_step"] == ""]

    summary = {
        "total_samples": len(rows),
        "processed_images": len(processed),
        "pending_images": len(pending),
        "domain_classification": f"{sum(1 for r in processed if r['domain_match'] is True)}/{len(processed)}",
        "first_error_localization": f"{sum(1 for r in err_cases if r['first_error_match'] is True)}/{len(err_cases)}",
        "no_error_detection": f"{sum(1 for r in no_err_cases if r['no_error_match'] is True)}/{len(no_err_cases)}",
        "misconception_classification": f"{sum(1 for r in processed if r['misconception_match'] is True)}/{len(processed)}",
        "uncertain_cases": sum(1 for r in processed if r["diagnosis_status"] == "uncertain"),
        "unsupported_cases": sum(1 for r in processed if r["diagnosis_status"] == "unsupported"),
        "pending_sample_ids": [r["sample_id"] for r in pending],
    }
    (OUT_DIR / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_lines = [
        "# STEPWISE Handwritten Dataset Evaluation Report",
        "",
        f"- **Total samples requested:** {summary['total_samples']}",
        f"- **Processed images:** {summary['processed_images']}",
        f"- **Pending (missing) images:** {summary['pending_images']}",
        f"- **Domain classification:** {summary['domain_classification']}",
        f"- **First-error localization:** {summary['first_error_localization']}",
        f"- **No-error detection:** {summary['no_error_detection']}",
        f"- **Misconception classification:** {summary['misconception_classification']}",
        f"- **Uncertain cases:** {summary['uncertain_cases']}",
        f"- **Unsupported cases:** {summary['unsupported_cases']}",
        "",
        "## Per-Sample Status",
        "",
        "| Sample | Image Status | Predicted Domain | Expected Domain | Pred Err Step | Exp Err Step | Diagnosis Status | Notes |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        report_lines.append(
            f"| {r['sample_id']} | {r['image_status']} | {r['predicted_domain']} | {r['expected_domain']} | "
            f"{r['predicted_first_error_step']} | {r['expected_first_error_step']} | {r['diagnosis_status']} | {r['notes']} |"
        )
    (OUT_DIR / "evaluation_report.md").write_text("\n".join(report_lines), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

