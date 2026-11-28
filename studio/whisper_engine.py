"""The app's side of the Hinglish speech model: starts studio/whisper_worker.py when there is Hindi to write down,
sends it the sound, and closes it again to free the memory.

REELRAPTOR_HINGLISH_DEVICE   auto (default: the graphics card if it works, else the processor) or cpu"""
import atexit
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

from . import config, fetch_model, gpu

LANG = "hi"
DEVICE = "cpu" if config.env("REELRAPTOR_HINGLISH_DEVICE", "auto").strip().lower() == "cpu" else "auto"
IDLE = float(config.env("REELRAPTOR_HINGLISH_IDLE_SECONDS", "180"))     # unused this long, it is closed
LOAD_WAIT = 600        # the first start can be slow (a virus scanner reading the new files)
QUIET_WAIT = 900       # longest silence while it works before it counts as stuck

_lock = threading.RLock()          # one piece of sound at a time
_now = {"proc": None, "lines": None, "device": "", "why": "", "timer": None, "busy": False}


class Failed(RuntimeError):
    pass


def device() -> str:
    """"cuda" or "cpu" while the model is loaded, "" when it isn't."""
    p = _now["proc"]
    return _now["device"] if p is not None and p.poll() is None else ""


def note() -> str:
    """A word to the person when the graphics card isn't being used."""
    if _now["device"] == "cpu" and DEVICE != "cpu":
        return ("The Hinglish model ran on the processor, which is much slower, because the graphics card couldn't be "
                "used. Details are in hinglish.log in the data folder's tmp folder.")
    return ""


def _log_file():
    return config.TMP_DIR / "hinglish.log"


def _reader(proc, lines):
    for line in proc.stdout:
        try:
            lines.put(json.loads(line))
        except ValueError:
            pass
    lines.put(None)                 # the process has ended


def _command(folder: Path, how: str) -> list:
    return [sys.executable, "-m", "studio.whisper_worker", str(folder), how]


def _next(wait: float) -> dict:
    try:
        got = _now["lines"].get(timeout=wait)
    except queue.Empty:
        _stop(kill=True)
        raise Failed("The Hinglish model stopped answering.") from None
    if got is None:
        _stop(kill=True)
        raise Failed("The Hinglish model closed unexpectedly.")
    return got


def _start(how: str):
    config.TMP_DIR.mkdir(parents=True, exist_ok=True)
    log = _log_file()
    if log.is_file() and log.stat().st_size > 1_000_000:
        log.unlink(missing_ok=True)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with open(log, "ab") as err:
        proc = subprocess.Popen(_command(fetch_model.folder(LANG), how), cwd=config.ROOT, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=err, text=True, encoding="utf-8", creationflags=flags)
    _now.update(proc=proc, lines=queue.Queue())
    threading.Thread(target=_reader, args=(proc, _now["lines"]), daemon=True, name="hinglish").start()
    got = _next(LOAD_WAIT)
    if not got.get("ready"):
        _stop(kill=True)
        raise Failed(f"The Hinglish model couldn't start: {got.get('error', 'no reason given')}")
    _now.update(device=got.get("device", "cpu"), why=got.get("why", ""))
    print(f"  Hinglish model ready on the {'graphics card' if _now['device'] == 'cuda' else 'processor'}"
          f" ({got.get('kind', '')}).", flush=True)


def _stop(kill=False):
    proc, _now["proc"] = _now["proc"], None
    if proc is None:
        return
    if not kill:
        try:
            proc.stdin.write(json.dumps({"quit": True}) + "\n")
            proc.stdin.close()
            proc.wait(timeout=10)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
    if proc.poll() is None:
        proc.kill()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass


def release(wait=True) -> bool:
    """Close the model and free its memory. With wait=False, False when it is busy right now."""
    if not _lock.acquire(blocking=wait):
        return False
    try:
        if _now["busy"]:
            return False
        if _now["timer"]:
            _now["timer"].cancel()
            _now["timer"] = None
        _stop()
        return True
    finally:
        _lock.release()


def _ask(path: str, on_progress, how: str) -> list:
    if device() == "":
        _stop(kill=True)
        _start(how)
    proc = _now["proc"]
    try:
        proc.stdin.write(json.dumps({"audio": path}) + "\n")
        proc.stdin.flush()
    except OSError:
        _stop(kill=True)
        raise Failed("The Hinglish model closed unexpectedly.") from None
    while True:
        got = _next(QUIET_WAIT)
        if "words" in got:
            return got["words"]
        if "error" in got:
            _stop(kill=True)
            raise Failed(f"The Hinglish model couldn't write this down: {got['error']}")
        if on_progress and "progress" in got:
            on_progress(got["progress"])


def _tidy(words: list) -> list:
    """In time order, every word long enough to be seen and never running into the next."""
    words = sorted(words, key=lambda w: w["s"])
    for i, w in enumerate(words):
        nxt = words[i + 1]["s"] if i + 1 < len(words) else w["e"] + 0.4
        w["e"] = round(max(w["s"] + 0.08, min(w["e"], nxt)), 2)
    return words


def transcribe(audio: np.ndarray, on_progress=None) -> list:
    """[{'w': word, 's': start_sec, 'e': end_sec}, ...] for 16 kHz sound, as whole 16-bit numbers."""
    if len(audio) < 4800 or float(np.sqrt((audio.astype(np.float32) ** 2).mean())) < 100:
        return []                              # silence: nothing to write, and no reason to load the model
    config.TMP_DIR.mkdir(parents=True, exist_ok=True)
    fd, path = tempfile.mkstemp(suffix=".pcm", dir=config.TMP_DIR)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(np.ascontiguousarray(audio, dtype="<i2").tobytes())
        with gpu.speech_turn(), _lock:
            if _now["timer"]:
                _now["timer"].cancel()
            _now["busy"] = True
            try:
                try:
                    words = _ask(path, on_progress, DEVICE)
                except Failed as e:
                    if DEVICE == "cpu":
                        raise
                    # the card can fail part way (full memory, a driver problem): this piece is done on the processor
                    print(f"  {e} Trying again on the processor.", flush=True)
                    words = _ask(path, on_progress, "cpu")
                    note_cpu = _now["why"] or str(e)
                    _stop()                    # the next piece tries the graphics card again
                    _now.update(device="cpu", why=note_cpu)
            finally:
                _now["busy"] = False
                if _now["proc"] is not None:
                    _now["timer"] = threading.Timer(IDLE, release, kwargs={"wait": False})
                    _now["timer"].daemon = True
                    _now["timer"].start()
        if on_progress:
            on_progress(1.0)
        return _tidy(words)
    finally:
        Path(path).unlink(missing_ok=True)


atexit.register(lambda: _stop(kill=True))
