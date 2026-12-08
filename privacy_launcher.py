"""Disable reconnection retention for the pinned Streamlit runtime."""
from streamlit.runtime.websocket_session_manager import WebsocketSessionManager

def disconnect_and_close(self, session_id):
    self.close_session(session_id)

def main():
    import streamlit
    from streamlit.web.cli import main as cli
    if streamlit.__version__ != "1.39.0":
        raise RuntimeError("Review session cleanup before upgrading Streamlit")
    WebsocketSessionManager.disconnect_session = disconnect_and_close
    cli()

if __name__ == "__main__":
    main()
