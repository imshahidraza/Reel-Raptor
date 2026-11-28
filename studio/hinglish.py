"""The Hinglish speech model: Oriserve's Whisper-Hindi2Hinglish-Apex (Apache-2.0), which writes spoken Hindi, with
the English mixed into it, in Roman letters.

It is downloaded once from its makers' own page on Hugging Face, pinned to one exact version, and rewritten for the
speech engine (studio/hinglish_convert.py). A download that is cut off carries on where it stopped. Get it ahead of
time with:  python -m studio.fetch_model hi"""
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

from . import config

REPO = "Oriserve/Whisper-Hindi2Hinglish-Apex"
REVISION = "f3214eed20b4e4d4144e739982d911f87b9cb223"
# the word list of the model it was trained from, used if the model's own page doesn't carry one
BASE_REPO = "openai/whisper-large-v3-turbo"
SITE = config.env("REELRAPTOR_HINGLISH_URL", "https://huggingface.co").rstrip("/")
FOLDER = "hinglish-apex-ct2"
NEEDS = ("model.bin", "config.json", "vocabulary.json", "tokenizer.json", "preprocessor_config.json")
ROOM_GB = 6                 # the download and the finished model sit side by side for a few minutes
WAIT = 60
BAD_FILES = 2               # studio/hinglish_convert.py ends with this when the downloaded files are no good


def ready(folder) -> bool:
    return all((Path(folder) / n).is_file() for n in NEEDS)


def _address(repo: str, revision: str, name: str) -> str:
    return f"{SITE}/{repo}/resolve/{revision}/{name}"


def _get(url: str, dest: Path, progress=None, optional=False) -> bool:
    """One file, resumed if part of it is already here. False for an optional file that doesn't exist."""
    if dest.is_file():
        return True
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.is_file() else 0
    headers = {"User-Agent": "ReelRaptor", **({"Range": f"bytes={have}-"} if have else {})}
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=WAIT)
    except urllib.error.HTTPError as e:
        if e.code == 404 and optional:
            return False
        if e.code == 416 and have:           # the part on disk doesn't fit the file any more: start it again
            part.unlink()
            return _get(url, dest, progress, optional)
        raise
    with r:
        resumed = bool(have) and r.status == 206
        got = have if resumed else 0
        length = int(r.headers.get("Content-Length") or 0)
        total = got + length if length else 0
        with open(part, "ab" if resumed else "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                got += len(chunk)
                if progress and total:
                    progress(got, total)
    if total and got < total:
        raise OSError("the download stopped before the end (it carries on from there next time)")
    part.replace(dest)
    return True


def _weights(work: Path, progress) -> None:
    """model.safetensors, or the numbered parts when the model is published in several."""
    if _get(_address(REPO, REVISION, "model.safetensors"), work / "model.safetensors", progress, optional=True):
        return
    index = work / "index.json"
    _get(_address(REPO, REVISION, "model.safetensors.index.json"), index)
    names = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
    for i, name in enumerate(names):
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise OSError("the model's list of files isn't usable")
        _get(_address(REPO, REVISION, name), work / name,
             lambda got, total, i=i: progress((i + got / total) * 1000, len(names) * 1000))


def _convert(source: Path, out: Path) -> None:
    """The rewrite runs in a process of its own: the speech engine's libraries stay out of the app, and the memory
    it takes is given back as soon as it ends. ValueError: the downloaded files are no good."""
    r = subprocess.run([sys.executable, "-m", "studio.hinglish_convert", str(source), str(out)], cwd=config.ROOT,
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"}, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode == 0:
        return
    why = (r.stderr.strip().splitlines() or [f"it stopped with code {r.returncode}"])[-1][:300]
    if r.returncode == BAD_FILES:
        raise ValueError(why)
    raise OSError(f"the model could not be prepared: {why}")


def install(folder, on_percent=lambda p: None) -> None:
    """Download and convert into `folder`. The folder appears only when the whole model is there."""
    folder = Path(folder)
    work = folder.with_name(folder.name + ".download")
    made = folder.with_name(folder.name + ".converting")
    work.mkdir(parents=True, exist_ok=True)
    started = any(work.iterdir())
    free = shutil.disk_usage(work).free / 1e9
    if free < ROOM_GB and not started:
        raise OSError(f"it needs about {ROOM_GB} GB of free disk space and this drive has {free:.1f} GB")

    last = [-1]

    def progress(got, total):
        pc = int(got * 100 / total)
        on_percent(min(90, pc * 90 // 100))
        if pc // 10 > last[0]:
            last[0] = pc // 10
            size = f" of {total / 1e9:.1f} GB" if total > 1_000_000 else ""
            print(f"  Hinglish model: {pc}%{size}", flush=True)

    _get(_address(REPO, REVISION, "config.json"), work / "config.json")
    _get(_address(REPO, REVISION, "generation_config.json"), work / "generation_config.json", optional=True)
    if not _get(_address(REPO, REVISION, "tokenizer.json"), work / "tokenizer.json", optional=True):
        _get(_address(BASE_REPO, "main", "tokenizer.json"), work / "tokenizer.json")
    _weights(work, progress)
    print("  Preparing the Hinglish model for the speech engine (a minute or two)...", flush=True)
    on_percent(92)
    shutil.rmtree(made, ignore_errors=True)
    try:
        _convert(work, made)
        (made / "SOURCE.txt").write_text(
            f"Whisper-Hindi2Hinglish-Apex by Oriserve, licensed under Apache-2.0.\n"
            f"https://huggingface.co/{REPO}  (version {REVISION})\n"
            "Changed by Reel Raptor only in file format: converted to CTranslate2, 16-bit weights.\n", encoding="utf-8")
        if not ready(made):
            raise OSError("the converted model is incomplete")
        shutil.rmtree(folder, ignore_errors=True)
        made.rename(folder)
    except ValueError:
        shutil.rmtree(work, ignore_errors=True)        # a bad download is not worth keeping: fetched again next time
        raise
    finally:
        shutil.rmtree(made, ignore_errors=True)
    shutil.rmtree(work, ignore_errors=True)
