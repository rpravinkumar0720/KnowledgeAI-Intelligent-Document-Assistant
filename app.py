"""Unified entry point for KnowledgeAI.

Run with:
    streamlit run app.py

Automatically starts the FastAPI backend in a background thread if it is not
already running, then renders the Streamlit UI.
"""

import threading
import time
from urllib.parse import urlparse

import requests
import uvicorn

from backend.config import get_settings
from frontend.ui import render_app


def _is_backend_up(url: str) -> bool:
    try:
        resp = requests.get(f"{url.rstrip('/')}/api/health", timeout=1.5)
        return resp.ok
    except requests.RequestException:
        return False


def _ensure_backend_running() -> None:
    settings = get_settings()
    if _is_backend_up(settings.api_base_url):
        return

    parsed = urlparse(settings.api_base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8505

    def _run_uvicorn() -> None:
        uvicorn.run(
            "backend.api:app",
            host=host,
            port=port,
            log_level="warning",
        )

    thread = threading.Thread(target=_run_uvicorn, daemon=True)
    thread.start()

    # Wait briefly for FastAPI to bind
    for _ in range(25):
        if _is_backend_up(settings.api_base_url):
            break
        time.sleep(0.25)


_ensure_backend_running()
render_app()
