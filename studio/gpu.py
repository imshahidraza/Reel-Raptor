"""One graphics card, shared by the Hinglish speech model and the AI model in Ollama.

A laptop card (8 GB) is too small to count on holding both, so when the AI is Ollama on this computer they take
turns: before speech is written down Ollama is asked to put its model away, and before the AI is asked anything the
speech model is closed. Each swap costs some seconds. With any other AI service there is nothing to share.

REELRAPTOR_GPU_SHARE=1   keep both loaded (for a card with room to spare)"""
import contextlib
import threading
import time
import urllib.parse

import httpx

from . import config

_turn = threading.Lock()


def taking_turns() -> bool:
    if config.env("REELRAPTOR_GPU_SHARE", "").strip() == "1":
        return False
    from . import ai
    try:
        if ai.provider() != "ollama":
            return False
        host = (urllib.parse.urlsplit(ai.base_url()).hostname or "").lower()
    except Exception:  # noqa: BLE001 - settings that can't be read: nothing to share
        return False
    return host in ("127.0.0.1", "localhost", "::1", "0.0.0.0", "host.docker.internal")


def _put_ollama_away():
    """Ask Ollama to unload what it holds, and wait until it has. Ollama not running is fine."""
    from . import ai
    root = ai.ollama_root()
    try:
        held = httpx.get(f"{root}/api/ps", timeout=5).json().get("models") or []
        if not held:
            return
        for m in held:
            httpx.post(f"{root}/api/generate", json={"model": m.get("name") or m.get("model"), "keep_alive": 0}, timeout=30)
        until = time.time() + 20
        while time.time() < until and httpx.get(f"{root}/api/ps", timeout=5).json().get("models"):
            time.sleep(0.25)
    except Exception:  # noqa: BLE001 - the speech model is tried anyway, and uses the processor if the card is full
        pass


@contextlib.contextmanager
def speech_turn():
    if not taking_turns():
        yield
        return
    with _turn:
        _put_ollama_away()
        yield


@contextlib.contextmanager
def ai_turn():
    if not taking_turns():
        yield
        return
    with _turn:
        from . import whisper_engine
        if whisper_engine.device() == "cuda":
            whisper_engine.release()
        yield
