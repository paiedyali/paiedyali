import unittest
from unittest.mock import Mock
from streamlit.runtime.websocket_session_manager import WebsocketSessionManager
from privacy_launcher import disconnect_and_close

class SessionDisconnectTest(unittest.TestCase):
    def test_closes_only_disconnected_session(self):
        manager = Mock(spec=WebsocketSessionManager)
        disconnect_and_close(manager, "synthetic-session")
        manager.close_session.assert_called_once_with("synthetic-session")
        manager.disconnect_session.assert_not_called()
