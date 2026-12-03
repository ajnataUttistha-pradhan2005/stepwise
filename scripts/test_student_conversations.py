"""Automated follow-up conversation test runner for Quick Learner & Needs More Support."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.models import TutorState  # noqa: E402
from core.tutor import get_initial_domain_hint, respond_to_student_turn  # noqa: E402
from core.validators import validate_domain_attempt  # noqa: E402

GT_PATH = ROOT / "assets" / "test_data" / "ground_truth.json"
CONV_DIR = ROOT / "assets" / "test_data" / "conversations"
OUT_DIR = ROOT / "outputs" / "conversations"
TRANSCRIPTS_DIR = OUT_DIR / "transcripts"


def run_profile_case(
    profile: str,
    sample: dict,
    case: dict,
    use_gemma: bool = True,
) -> dict:
    """Run one student conversation fixture against the shared diagnosis and tutor engine."""
    sid = sample["sample_id"]
    diag = validate_domain_attempt(
        question=sample["question"],
        steps=sample["student_steps"],
        sample_id=sid,
    )
    if sample.get("correct_result"):
        diag.final_answer = sample["correct_result"]

    mode = "quick" if profile == "quick_learner" else "support"
    state = TutorState(learner_mode=mode)
    initial_hint = get_initial_domain_hint(diag, state)

    transcript = [{"role": "tutor", "action": state.last_action, "content": initial_hint}]
    turn_checks: list[dict] = []
    premature_answer_leak = False

    for t_idx, turn in enumerate(case["turns"], start=1):
        res = respond_to_student_turn(
            question=sample["question"],
            steps=sample["student_steps"],
            diagnosis=diag,
            state=state,
            student_message=turn["student"],
            is_correction=bool(turn.get("is_correction", False)),
            use_gemma=use_gemma,
        )
        transcript.append({"role": "student", "content": turn["student"]})
        transcript.append({"role": "tutor", "action": res.action, "content": res.reply})

        action_ok = res.action == turn["expected_tutor_action"]
        corr_ok = True
        if turn.get("is_correction"):
            corr_ok = bool(res.correction_result and res.correction_result.accepted)

        if (
            not state.solved
            and sample.get("correct_result")
            and sample["correct_result"] in res.reply
        ):
            premature_answer_leak = True

        turn_checks.append(
            {
                "turn": t_idx,
                "expected_action": turn["expected_tutor_action"],
                "actual_action": res.action,
                "action_match": action_ok,
                "correction_verified": corr_ok,
            }
        )

    TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    (TRANSCRIPTS_DIR / f"{sid}_{profile}.json").write_text(
        json.dumps(transcript, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    all_turns_ok = all(tc["action_match"] and tc["correction_verified"] for tc in turn_checks)
    reached_goal = state.solved or (diag.status == "no_error")
    passed = all_turns_ok and reached_goal and not premature_answer_leak

    return {
        "sample_id": sid,
        "profile": profile,
        "domain": diag.domain,
        "diagnosis_status": diag.status,
        "passed": passed,
        "reached_goal": reached_goal,
        "premature_answer_leak": premature_answer_leak,
        "turn_checks": turn_checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run STEPWISE follow-up conversation tests.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sample", help="Sample ID to test, e.g. HW03")
    group.add_argument("--all", action="store_true", help="Test all 10 samples for both profiles")
    parser.add_argument("--no-gemma", action="store_true", help="Run deterministic tutor fallback without Ollama calls")
    args = parser.parse_args()

    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    sample_map = {s["sample_id"]: s for s in gt["samples"]}

    results: list[dict] = []
    for profile in ("quick_learner", "needs_more_support"):
        fixture = json.loads((CONV_DIR / f"{profile}.json").read_text(encoding="utf-8"))
        for case in fixture["cases"]:
            sid = case["sample_id"]
            if args.sample and sid.upper() != args.sample.upper():
                continue
            results.append(
                run_profile_case(
                    profile=profile,
                    sample=sample_map[sid],
                    case=case,
                    use_gemma=not args.no_gemma,
                )
            )

    if not results:
        raise SystemExit(f"No conversation cases matched: {args.sample}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    passed_count = sum(1 for r in results if r["passed"])
    summary = {
        "total_runs": len(results),
        "passed": f"{passed_count}/{len(results)}",
        "gemma_enabled": not args.no_gemma,
        "results": results,
    }
    (OUT_DIR / "conversation_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "# STEPWISE Student Conversation Evaluation Report",
        "",
        f"- **Total conversation runs:** {summary['total_runs']}",
        f"- **Passed:** {summary['passed']}",
        f"- **Gemma NL phrasing enabled:** {summary['gemma_enabled']}",
        "",
        "| Sample | Profile | Domain | Diagnosis | Goal Reached | No Early Leak | Passed |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['sample_id']} | {r['profile']} | {r['domain']} | {r['diagnosis_status']} | "
            f"{r['reached_goal']} | {not r['premature_answer_leak']} | {r['passed']} |"
        )
    (OUT_DIR / "conversation_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"total_runs": summary["total_runs"], "passed": summary["passed"]}, indent=2))


if __name__ == "__main__":
    main()
