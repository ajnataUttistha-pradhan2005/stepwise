"""End-to-end UI tests for the redesigned STEPWISE Streamlit app."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_full_flow_both_modes_chat_and_correction() -> None:
    with patch("core.gemma_client.GemmaClient.check_status", return_value=(False, "Offline test mode")):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        assert not at.exception

        # Select HW03 in sidebar and load sample text
        at.sidebar.selectbox[0].set_value("HW03").run()
        load_btn = [b for b in at.sidebar.button if "Load HW03 text" in b.label][0]
        load_btn.click().run()
        assert not at.exception

        # Run diagnosis
        check_btn = [b for b in at.button if b.label == "Check My Working"][0]
        check_btn.click().run()
        assert not at.exception
        assert any("Step 3" in e.value for e in at.error)

        # Switch to Needs more support and click quick support button
        at.sidebar.radio[0].set_value("Needs more support").run()
        confused_btn = [b for b in at.button if "explain simpler" in b.label][0]
        confused_btn.click().run()
        assert not at.exception

        # Submit follow-up chat message via form
        followup_input = [ti for ti in at.text_input if "follow-up" in ti.label.lower()][0]
        followup_input.set_value("Is 3 squared equal to 9?").run()
        send_btn = [b for b in at.button if b.label == "Send message"][0]
        send_btn.click().run()
        assert not at.exception

        # Submit correction via form
        corr_input = [ti for ti in at.text_input if "corrected Step 3" in ti.label][0]
        corr_input.set_value("d = sqrt(9 + 16)").run()
        corr_btn = [b for b in at.button if b.label == "Check My Correction"][0]
        corr_btn.click().run()
        assert not at.exception
        assert any("Verified!" in s.value for s in at.success)
