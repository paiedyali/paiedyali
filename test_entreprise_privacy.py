import unittest
from unittest.mock import patch, Mock
from entreprise_privacy import purge_analysis

class PrivacyTests(unittest.TestCase):
    def test_cleanup_only_current_session(self):
        upload = Mock()
        state = {"entreprise_upload_generation": 2, "entreprise_pdf_2": upload,
                 "pd_tech_metrics_example": True, "pd_tech_organisms_example": True,
                 "entreprise_identity": {"id": "fake"}, "unrelated": 1}
        ctx = Mock(session_id="session-a")
        with patch("entreprise_privacy.st.session_state", state), patch("entreprise_privacy.get_script_run_ctx", return_value=ctx):
            purge_analysis()
        ctx.uploaded_file_mgr.remove_session_files.assert_called_once_with("session-a")
        upload.close.assert_called_once()
        self.assertEqual(state, {"entreprise_upload_generation": 3, "entreprise_identity": {"id": "fake"}, "unrelated": 1})

    def test_no_widget_still_removes_session_uploads(self):
        state = {}
        ctx = Mock(session_id="session-b")
        with patch("entreprise_privacy.st.session_state", state), patch("entreprise_privacy.get_script_run_ctx", return_value=ctx):
            purge_analysis()
        ctx.uploaded_file_mgr.remove_session_files.assert_called_once_with("session-b")
        self.assertEqual(state["entreprise_upload_generation"], 1)

    def test_missing_context_fails_closed(self):
        state = {"entreprise_upload_generation": 1}
        with patch("entreprise_privacy.st.session_state", state), patch("entreprise_privacy.get_script_run_ctx", return_value=None):
            with self.assertRaises(RuntimeError):
                purge_analysis()
        self.assertEqual(state["entreprise_upload_generation"], 1)

if __name__ == "__main__":
    unittest.main()
