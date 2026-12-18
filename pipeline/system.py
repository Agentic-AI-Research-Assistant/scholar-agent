"""
system.py

Loads every model once per process, and can start doing so in the
background as soon as the server starts (see pipeline/serve.py), rather
than when the first visitor opens the app.

    start_loading()   begin loading in a background thread (returns at once)
    get_system()      the loaded (agent, info); waits if loading is still running,
                      and loads right away if nothing started it
    status()          'idle', 'loading', 'ready' or 'error'

The app and the launcher share this module, because Streamlit runs the
app inside the same Python process that started it.
"""

import threading
import time

_lock = threading.Lock()
_state = {"thread": None, "system": None, "error": None, "started": None, "seconds": None}


def _load():
    from pipeline import agent  # looked up at call time, so tests can replace build_system
    try:
        system = agent.build_system()
        with _lock:
            _state["system"] = system
    except Exception as err:  # reported to the app, which shows it
        with _lock:
            _state["error"] = err
    finally:
        with _lock:
            _state["seconds"] = round(time.time() - _state["started"], 1)


def start_loading():
    """Begin loading in the background, unless loading already started."""
    with _lock:
        if _state["thread"] is not None:
            return
        _state["started"] = time.time()
        _state["thread"] = threading.Thread(target=_load, name="model-loader", daemon=True)
        _state["thread"].start()


def get_system():
    """
    The loaded system, as returned by pipeline.agent.build_system().

    Raises:
        Exception: Whatever made loading fail.
    """
    start_loading()
    _state["thread"].join()
    if _state["error"] is not None:
        raise _state["error"]
    return _state["system"]


def status():
    with _lock:
        if _state["error"] is not None:
            return "error"
        if _state["system"] is not None:
            return "ready"
        return "loading" if _state["thread"] is not None else "idle"


def load_seconds():
    """How long loading took, once it has finished."""
    return _state["seconds"]


def reset():
    """Forget everything (for tests)."""
    with _lock:
        _state.update(thread=None, system=None, error=None, started=None, seconds=None)
