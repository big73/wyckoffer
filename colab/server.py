"""Start uvicorn server in a non-blocking daemon background thread for Colab."""

from __future__ import annotations

import threading
from typing import Any, List, Optional

from api.main import app, set_model_and_classes
from api.models.yolo_model import load_yolo_model


def start_colab_server(
    port: int = 8000,
    model_path: Optional[str] = None,
    model: Optional[Any] = None,
    classes: Optional[List[str]] = None,
) -> threading.Thread:
    """Start uvicorn server in a non-blocking daemon background thread."""
    import uvicorn

    if model is not None or classes is not None:
        set_model_and_classes(model=model, classes=classes)
    elif model_path:
        app.state.model = load_yolo_model(model_path)

    config = uvicorn.Config(app=app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    print(f"FastAPI server started on http://127.0.0.1:{port}")
    return thread

