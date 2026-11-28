"""Runs the Hinglish speech model in a process of its own. Closing it hands all of the graphics card's memory back
(for the AI model in Ollama), and its libraries never meet the English model's.

Started by studio/whisper_engine.py:  python -m studio.whisper_worker <model folder> <auto|cpu>
It talks in lines of JSON. It first says {"ready": true, "device": ...}. Then for each {"audio": <file of raw
16 kHz 16-bit sound>} it answers with {"progress": 0..1} lines and ends with {"words": [...]} or {"error": ...}."""
import ctypes
import json
import os
import sys
from pathlib import Path

import numpy as np


def _find_gpu_libraries():
    """NVIDIA's maths library (cuBLAS) comes from the nvidia-cublas-cu12 package. The speech engine looks for it by
    name only, so its folder is added to the search path and the library is loaded ahead of time."""
    try:
        import nvidia
    except ImportError:
        return
    for base in list(nvidia.__path__):
        folder = Path(base) / "cublas" / ("bin" if os.name == "nt" else "lib")
        if not folder.is_dir():
            continue
        if os.name == "nt":
            os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")
            os.add_dll_directory(str(folder))
            names = ("cublasLt64_12.dll", "cublas64_12.dll")
        else:
            names = ("libcublasLt.so.12", "libcublas.so.12")
        for name in names:
            try:
                ctypes.CDLL(str(folder / name), **({} if os.name == "nt" else {"mode": ctypes.RTLD_GLOBAL}))
            except OSError as e:
                print(f"Could not load {name}: {e}", file=sys.stderr, flush=True)


def _load(folder: str, device: str):
    """The model on the graphics card if it can be used there, else on the processor. Each choice is tried on a
    second of silence first, because a missing library only shows up when the model is actually run."""
    import ctranslate2
    from faster_whisper import WhisperModel
    tries, why = [], []
    if device != "cpu":
        if ctranslate2.get_cuda_device_count() > 0:
            # 8-bit weights use the least memory; some newer cards need 16-bit
            tries += [("cuda", "int8_float16"), ("cuda", "float16")]
        else:
            why.append("no NVIDIA graphics card was found")
    tries.append(("cpu", "int8"))
    for dev, kind in tries:
        try:
            model = WhisperModel(folder, device=dev, compute_type=kind, cpu_threads=max(4, (os.cpu_count() or 8) // 2))
            test, _ = model.transcribe(np.zeros(16000, np.float32), language="en", beam_size=1, temperature=0.0,
                                       word_timestamps=True, vad_filter=False)
            list(test)
            return model, dev, kind, "; ".join(why)
        except Exception as e:  # noqa: BLE001 - the next way of running it is tried
            why.append(f"{dev} {kind}: {str(e)[:200]}")
            print(why[-1], file=sys.stderr, flush=True)
    raise RuntimeError("; ".join(why))


def _words(model, audio, say) -> list:
    # "en" is how this model is meant to be asked: it then writes Hindi in Roman letters
    segments, _ = model.transcribe(audio, language="en", task="transcribe", beam_size=5, word_timestamps=True,
                                   vad_filter=True, vad_parameters={"min_silence_duration_ms": 500},
                                   condition_on_previous_text=False)
    long = max(len(audio) / 16000, 0.1)
    words = []
    for seg in segments:
        for w in seg.words or []:
            text = w.word.strip()
            if text:
                words.append({"w": text[:60], "s": round(float(w.start), 2), "e": round(float(w.end), 2)})
        say({"progress": round(min(0.99, float(seg.end) / long), 3)})
    return words


def main():
    # Only our own lines go to the app: anything a library prints goes to the log instead.
    talk = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def say(message):
        talk.write(json.dumps(message) + "\n")
        talk.flush()

    folder, device = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "auto"
    try:
        _find_gpu_libraries()
        model, dev, kind, why = _load(folder, device)
    except Exception as e:  # noqa: BLE001
        say({"error": str(e)[:600]})
        return 1
    say({"ready": True, "device": dev, "kind": kind, "why": why[:600]})
    for line in sys.stdin:
        try:
            ask = json.loads(line)
        except ValueError:
            continue
        if ask.get("quit"):
            break
        try:
            audio = np.fromfile(ask["audio"], dtype="<i2").astype(np.float32) / 32768.0
            say({"words": _words(model, audio, say)})
        except Exception as e:  # noqa: BLE001
            say({"error": str(e)[:600]})
    return 0


if __name__ == "__main__":
    sys.exit(main())
