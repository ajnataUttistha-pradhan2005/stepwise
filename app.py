"""STEPWISE - Adaptive Maths Tutor."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from core.gemma_client import GemmaClient
from core.image_understanding import extract_question_and_steps
from core.models import CorrectionResult, DomainDiagnosis, ExtractionResult, TutorState
from core.ocr import validate_and_preprocess_image
from core.reasoning import diagnose_problem
from core.tutor import get_initial_domain_hint, respond_to_student_turn
from core.validators.common import strip_step_prefix, to_student_latex

GT_PATH = Path(__file__).parent / "assets" / "test_data" / "ground_truth.json"
IMAGES_DIR = Path(__file__).parent / "assets" / "test_data" / "images"

st.set_page_config(
    page_title="STEPWISE Maths Tutor",
    layout="wide",
)

CUSTOM_CSS = """
<style>
.stApp { background-color: #0B1120; color: #F1F5F9; }
.block-container { padding-top: 2.8rem; padding-bottom: 2.5rem; max-width: 1320px; }
.stepwise-banner {
    background: linear-gradient(135deg, #1E293B 0%, #1E3A8A 100%);
    color: #F8FAFC;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 1.15rem 1.5rem;
    margin-bottom: 1rem;
}
.stepwise-banner h1 { margin: 0; font-size: 1.65rem; font-weight: 700; color: #FFFFFF; }
.stepwise-banner p { margin: 0.3rem 0 0 0; font-size: 0.94rem; color: #CBD5E1; }
.prog-row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 1.1rem; }
.prog-pill {
    padding: 0.3rem 0.85rem; border-radius: 999px; font-size: 0.82rem; font-weight: 600;
    background: #1E293B; color: #94A3B8; border: 1px solid #334155;
}
.prog-done { background: #064E3B; color: #A7F3D0; border-color: #10B981; }
.prog-active { background: #1D4ED8; color: #FFFFFF; border-color: #60A5FA; }
.step-card {
    border-radius: 10px; padding: 0.7rem 0.95rem; margin-bottom: 0.5rem;
    border-left: 4px solid #475569; background: #1E293B; color: #F1F5F9;
}
.step-valid { border-left-color: #22C55E; background: #052E16; color: #DCFCE7; }
.step-error { border-left-color: #EF4444; background: #450A0A; color: #FEE2E2; }
.step-downstream { border-left-color: #64748B; background: #1E293B; color: #94A3B8; }
.step-warn { border-left-color: #F59E0B; background: #422006; color: #FEF3C7; }
.step-card code {
    background: rgba(15, 23, 42, 0.7);
    color: #F8FAFC;
    padding: 0.15rem 0.4rem;
    border-radius: 4px;
}
</style>
"""


@st.cache_resource(show_spinner="Checking local Ollama...")
def get_gemma_client() -> GemmaClient:
    return GemmaClient()



def _load_ground_truth_samples() -> list[dict]:
    if not GT_PATH.is_file():
        return []
    return json.loads(GT_PATH.read_text(encoding="utf-8")).get("samples", [])


def _init_session_state() -> None:
    defaults = {
        "uploaded_image_bytes": None,
        "uploaded_image_name": None,
        "extraction_result": None,
        "question_val": "",
        "steps_val": "",
        "diagnosis": None,
        "tutor_state": TutorState(learner_mode="quick"),
        "tutor_messages": [],
        "correction_result": None,
        "learner_profile": "Quick learner",
        "selected_sample": "Custom / Upload",
        "editor_version": 0,
        "chat_version": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_diagnosis_and_tutor() -> None:
    mode = "quick" if st.session_state.learner_profile == "Quick learner" else "support"
    st.session_state.diagnosis = None
    st.session_state.tutor_state = TutorState(learner_mode=mode)
    st.session_state.tutor_messages = []
    st.session_state.correction_result = None


def _run_diagnosis(question: str, transcript: str, sample_id: str | None, use_gemma: bool) -> None:
    steps = [strip_step_prefix(line) for line in transcript.splitlines() if line.strip()]
    diag = diagnose_problem(
        question=question.strip(),
        steps=steps,
        sample_id=sample_id,
        use_gemma=use_gemma,
    )
    mode = "quick" if st.session_state.learner_profile == "Quick learner" else "support"
    state = TutorState(learner_mode=mode)
    st.session_state.diagnosis = diag
    st.session_state.tutor_state = state
    st.session_state.tutor_messages = []
    st.session_state.correction_result = None

    initial_hint = get_initial_domain_hint(diag, state)
    st.session_state.tutor_messages.append(("assistant", initial_hint))


def _render_progress_bar() -> None:
    has_img = st.session_state.uploaded_image_bytes is not None
    has_txt = bool(st.session_state.question_val.strip() or st.session_state.steps_val.strip())
    diag: DomainDiagnosis | None = st.session_state.diagnosis
    tutor: TutorState = st.session_state.tutor_state
    corr: CorrectionResult | None = st.session_state.correction_result
    solved = (diag is not None and diag.status == "no_error") or (corr is not None and corr.accepted)

    stages = [
        ("1. Upload / Sample", has_img or has_txt),
        ("2. Review Text", has_txt),
        ("3. Diagnosis", diag is not None),
        ("4. Guided Tutor", diag is not None and len(tutor.hint_history) > 0),
        ("5. Verified", solved),
    ]
    active_set = False
    pills = ['<div class="prog-row">']
    for label, done in stages:
        if done:
            cls = "prog-pill prog-done"
        elif not active_set:
            cls = "prog-pill prog-active"
            active_set = True
        else:
            cls = "prog-pill"
        pills.append(f'<span class="{cls}">{label}</span>')
    pills.append("</div>")
    st.markdown("".join(pills), unsafe_allow_html=True)


def _render_diagnosis(diag: DomainDiagnosis) -> None:
    domain_nice = diag.domain.replace("_", " ").title()
    st.markdown(f"**Topic:** `{domain_nice}`")

    if diag.status == "no_error":
        st.success(f"No mathematical error found  {diag.reasoning}")
    elif diag.status == "verified":
        st.error(f"First error at **Step {diag.first_error_step}**  {diag.reasoning}")
    else:
        st.warning(diag.reasoning)

    if diag.evidence:
        with st.expander("Why STEPWISE flagged this"):
            for ev in diag.evidence:
                st.write(f"- {ev}")

    for chk in diag.step_checks:
        num = chk.line_index + 1
        if chk.transition_status in ("initial", "valid"):
            cls, icon, label = "step-card step-valid", "OK", "Valid"
        elif chk.transition_status == "first_error":
            cls, icon, label = "step-card step-error", "ERROR", "First Error"
        elif chk.transition_status == "downstream":
            cls, icon, label = "step-card step-downstream", "NEXT", "Downstream (not blamed)"
        else:
            cls, icon, label = "step-card step-warn", "CHECK", "Needs review"
        msg_html = f"<br/><small>{chk.message}</small>" if chk.message else ""
        st.markdown(
            f'<div class="{cls}"><strong>[{icon}] Step {num} - {label}</strong>{msg_html}</div>',
            unsafe_allow_html=True,
        )
        latex_expr = to_student_latex(chk.original_text)
        # Render as LaTeX when expression contains math symbols/operators; otherwise clean markdown
        if any(sym in chk.original_text for sym in ("=", "+", "-", "^", "sqrt", "pi", "/", "(", "sin", "cos", "tan")):
            st.latex(latex_expr)
        else:
            st.markdown(f"> {chk.original_text}")


def main() -> None:
    """Render the clean STEPWISE single-page application."""
    _init_session_state()
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    gemma = get_gemma_client()
    ollama_ok, ollama_msg = gemma.check_status()
    samples = _load_ground_truth_samples()
    sample_map = {s["sample_id"]: s for s in samples}

    # Sidebar: Mode, Samples, AI Status
    with st.sidebar:
        st.header("Settings & Samples")
        profile = st.radio(
            "Learner mode",
            ["Quick learner", "Needs more support"],
            key="learner_profile",
            help="Quick learner gives concise Socratic hints. Needs more support breaks concepts down with simpler examples.",
        )
        st.session_state.tutor_state.learner_mode = (
            "quick" if profile == "Quick learner" else "support"
        )

        st.divider()
        options = ["Custom / Upload"] + [s["sample_id"] for s in samples]
        selected = st.selectbox("Test Sample (HW01-HW10)", options, key="selected_sample")
        if selected != "Custom / Upload" and selected in sample_map:
            s_obj = sample_map[selected]
            st.caption(f"Topic: {s_obj['domain_label']}")
            img_path = IMAGES_DIR / s_obj["image_filename"]
            if img_path.is_file():
                if st.button(f"Load {selected} photo", width="stretch"):
                    st.session_state.uploaded_image_bytes = img_path.read_bytes()
                    st.session_state.uploaded_image_name = img_path.name
                    st.session_state.extraction_result = None
                    _reset_diagnosis_and_tutor()
                    st.rerun()
            else:
                st.info(f"Photo `{img_path.name}` not yet added.")
                if st.button(f"Load {selected} text (no photo)", width="stretch"):
                    st.session_state.question_val = s_obj["question"]
                    st.session_state.steps_val = "\n".join(
                        f"{i}. {st_line}" for i, st_line in enumerate(s_obj["student_steps"], start=1)
                    )
                    st.session_state.editor_version += 1
                    _reset_diagnosis_and_tutor()
                    st.rerun()

        st.divider()
        if ollama_ok:
            st.success(f"Local AI: {ollama_msg}")
        else:
            st.warning(f"Local AI offline: {ollama_msg}")
        use_gemma = st.checkbox("Use Gemma 4 for hints & reasoning", value=ollama_ok)

        if st.button("Reset session", width="stretch"):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()

    # Header Banner + Progress
    st.markdown(
        '<div class="stepwise-banner">'
        "<h1>STEPWISE - Local-First Maths Tutor</h1>"
        "<p>Upload your handwritten solution. STEPWISE finds the earliest mistake and guides you to fix it.</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    _render_progress_bar()

    left_col, right_col = st.columns([1.0, 1.2], gap="large")

    # LEFT COLUMN: Upload, Vision Extraction, Editable Review
    with left_col:
        with st.container(border=True):
            st.subheader("Step 1: Upload & Read Photo")
            uploaded = st.file_uploader(
                "Upload PNG, JPG, JPEG, or WEBP (max 8 MB)",
                type=["png", "jpg", "jpeg", "webp"],
            )
            if uploaded is not None:
                raw = uploaded.getvalue()
                if raw != st.session_state.uploaded_image_bytes:
                    _, err = validate_and_preprocess_image(raw)
                    if err:
                        st.error(err)
                    else:
                        st.session_state.uploaded_image_bytes = raw
                        st.session_state.uploaded_image_name = uploaded.name
                        st.session_state.extraction_result = None

            if st.session_state.uploaded_image_bytes is not None:
                st.image(
                    st.session_state.uploaded_image_bytes,
                    caption=st.session_state.uploaded_image_name or "Uploaded page",
                    width="stretch",
                )
                if st.button("Read Handwriting (Gemma 4 Vision)", type="primary", width="stretch"):
                    with st.spinner("Reading image locally with Gemma 4 Vision..."):
                        ext = extract_question_and_steps(
                            st.session_state.uploaded_image_bytes, client=gemma
                        )
                    st.session_state.extraction_result = ext
                    if ext.status == "ok":
                        st.session_state.question_val = ext.question
                        st.session_state.steps_val = "\n".join(
                            f"{s.step_number}. {s.transcription}" for s in ext.steps
                        )
                        st.session_state.editor_version += 1
                        _reset_diagnosis_and_tutor()
                    st.rerun()


            ext_res: ExtractionResult | None = st.session_state.extraction_result
            if ext_res is not None:
                if ext_res.status == "ok":
                    if ext_res.needs_manual_review:
                        st.warning("Extracted with uncertain handwriting. Please review carefully below.")
                    else:
                        st.success("Extracted locally! Review the question and steps below.")
                else:
                    st.error(ext_res.message or "Vision could not read this image. Enter text manually below.")
                if ext_res.raw_response:
                    with st.expander("Raw model output"):
                        st.code(ext_res.raw_response)

        with st.container(border=True):
            st.subheader("Step 2: Review & Check Working")
            ver = st.session_state.editor_version
            q_val = st.text_input(
                "Question",
                value=st.session_state.question_val,
                key=f"q_input_{ver}",
                placeholder="e.g. Find the distance between A(2, 3) and B(5, 7).",
            )
            s_val = st.text_area(
                "Your steps (one per line)",
                value=st.session_state.steps_val,
                key=f"s_input_{ver}",
                height=165,
                placeholder="1. d = sqrt((x2 - x1)^2 + (y2 - y1)^2)\n2. d = sqrt((5 - 2)^2 + (7 - 3)^2)\n3. d = sqrt(3 + 16)\n4. d = sqrt(19)",
            )
            st.session_state.question_val = q_val
            st.session_state.steps_val = s_val

            if st.button("Check My Working", type="primary", width="stretch"):
                sid = selected if selected != "Custom / Upload" else None
                _run_diagnosis(q_val, s_val, sample_id=sid, use_gemma=use_gemma and ollama_ok)
                st.rerun()

    # RIGHT COLUMN: Diagnosis, Tutor Chat, Correction Verification
    with right_col:
        diag: DomainDiagnosis | None = st.session_state.diagnosis
        if diag is None:
            with st.container(border=True):
                st.subheader("Step 3: Diagnosis & Guided Tutor")
                st.info(
                    "Upload a photo or select a sample (**HW01-HW10**) in the sidebar, "
                    "review the question and steps, then click **Check My Working**."
                )
        else:
            with st.container(border=True):
                st.subheader("Step 3: Diagnosis")
                _render_diagnosis(diag)

            with st.container(border=True):
                st.subheader(f"Step 4: Guided Tutor ({profile})")
                for role, msg in st.session_state.tutor_messages:
                    with st.chat_message(role):
                        st.write(msg)

                steps_list = [strip_step_prefix(l) for l in st.session_state.steps_val.splitlines() if l.strip()]

                # Quick support buttons
                qb1, qb2, qb3 = st.columns(3)
                with qb1:
                    if st.button("I'm confused  explain simpler", width="stretch"):
                        turn = respond_to_student_turn(
                            question=st.session_state.question_val,
                            steps=steps_list,
                            diagnosis=diag,
                            state=st.session_state.tutor_state,
                            student_message="I'm confused, can you explain this simpler?",
                            is_correction=False,
                            use_gemma=use_gemma and ollama_ok,
                            client=gemma,
                        )
                        st.session_state.tutor_messages.append(("user", "I'm confused  explain simpler"))
                        st.session_state.tutor_messages.append(("assistant", turn.reply))
                        st.rerun()
                with qb2:
                    if st.button("Show a simpler example", width="stretch"):
                        turn = respond_to_student_turn(
                            question=st.session_state.question_val,
                            steps=steps_list,
                            diagnosis=diag,
                            state=st.session_state.tutor_state,
                            student_message="I'm not sure, can you show a simpler example?",
                            is_correction=False,
                            use_gemma=use_gemma and ollama_ok,
                            client=gemma,
                        )
                        st.session_state.tutor_messages.append(("user", "Show a simpler example"))
                        st.session_state.tutor_messages.append(("assistant", turn.reply))
                        st.rerun()
                with qb3:
                    if st.button("Show full solution", width="stretch"):
                        turn = respond_to_student_turn(
                            question=st.session_state.question_val,
                            steps=steps_list,
                            diagnosis=diag,
                            state=st.session_state.tutor_state,
                            student_message="Please show me the full answer with steps.",
                            is_correction=False,
                            use_gemma=use_gemma and ollama_ok,
                            client=gemma,
                        )
                        st.session_state.tutor_messages.append(("user", "Show full solution with steps"))
                        st.session_state.tutor_messages.append(("assistant", turn.reply))
                        st.rerun()

                fcol1, fcol2 = st.columns([3.2, 1.0])
                cver = st.session_state.chat_version
                with fcol1:
                    followup = st.text_input(
                        "Ask a follow-up question or share your thinking",
                        key=f"followup_input_{cver}",
                    )
                with fcol2:
                    st.write("")
                    st.write("")
                    send_clicked = st.button("Send message", width="stretch")
                if send_clicked and followup.strip():
                    turn = respond_to_student_turn(
                        question=st.session_state.question_val,
                        steps=steps_list,
                        diagnosis=diag,
                        state=st.session_state.tutor_state,
                        student_message=followup.strip(),
                        is_correction=False,
                        use_gemma=use_gemma and ollama_ok,
                        client=gemma,
                    )
                    st.session_state.tutor_messages.append(("user", followup.strip()))
                    st.session_state.tutor_messages.append(("assistant", turn.reply))
                    st.session_state.chat_version += 1
                    st.rerun()

            if diag.status == "verified" and diag.first_error_step is not None:
                with st.container(border=True):
                    st.subheader(f"Step 5: Fix Step {diag.first_error_step}")
                    corr_text = st.text_input(
                        f"Enter your corrected Step {diag.first_error_step}",
                        key="correction_input",
                        placeholder="Type the corrected equation or expression",
                    )
                    corr_clicked = st.button("Check My Correction", type="primary", width="stretch")
                    if corr_clicked and corr_text.strip():
                        turn = respond_to_student_turn(
                            question=st.session_state.question_val,
                            steps=steps_list,
                            diagnosis=diag,
                            state=st.session_state.tutor_state,
                            student_message=corr_text.strip(),
                            is_correction=True,
                            use_gemma=use_gemma and ollama_ok,
                            client=gemma,
                        )
                        st.session_state.correction_result = turn.correction_result
                        st.session_state.tutor_messages.append(("user", f"Correction: {corr_text.strip()}"))
                        st.session_state.tutor_messages.append(("assistant", turn.reply))
                        st.rerun()

                    corr_res: CorrectionResult | None = st.session_state.correction_result
                    if corr_res is not None:
                        if corr_res.accepted:
                            st.success(corr_res.message)
                        else:
                            st.error(corr_res.message)


if __name__ == "__main__":
    main()


