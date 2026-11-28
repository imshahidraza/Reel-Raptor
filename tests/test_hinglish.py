"""Hinglish captions on this computer: the model is downloaded (carrying on after a cut), converted and run in its own
process; the video pipeline keeps its words as they are and sends no sound anywhere; Ollama gets room for a long
transcript, and takes turns with the speech model on the graphics card. The model here is a tiny made-up one
(tests/tiny_whisper.py) served from this machine, so this proves the parts fit, not how well Hinglish is heard."""
import json
import os
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, "tests")
import tiny_whisper   # noqa: E402

DATA = Path(tempfile.mkdtemp(prefix="rr-hinglish-"))
SITE = DATA / "site"
asked = []                      # (path, Range header)


class Page(BaseHTTPRequestHandler):
    """A model page like Hugging Face's, with resumed downloads."""
    def log_message(self, *a):
        pass

    def do_GET(self):
        asked.append((self.path, self.headers.get("Range")))
        f = SITE / self.path.lstrip("/")
        if not f.is_file():
            self.send_response(404)
            self.end_headers()
            return
        data = f.read_bytes()
        start = int(self.headers["Range"].split("=")[1].rstrip("-")) if self.headers.get("Range") else 0
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        self.wfile.write(data[start:])


web = ThreadingHTTPServer(("127.0.0.1", 0), Page)
threading.Thread(target=web.serve_forever, daemon=True).start()
os.environ.update(REELRAPTOR_DATA=str(DATA / "data"), REELRAPTOR_MODELS=str(DATA / "models"), DATABASE_URL="", REELRAPTOR_VERIFY_EMAIL="0", REELRAPTOR_ACCOUNTS="0",
                  REELRAPTOR_HINGLISH_URL=f"http://127.0.0.1:{web.server_address[1]}", REELRAPTOR_HINGLISH_DEVICE="cpu",
                  REELRAPTOR_AI_PROVIDER="gemini", REELRAPTOR_AI_MODELS="text-model", REELRAPTOR_AI_KEY="k" * 40,
                  REELRAPTOR_AI_KEY_FILE="", REELRAPTOR_AI_BASE_URL="", REELRAPTOR_GPU_SHARE="", REELRAPTOR_OLLAMA_CONTEXT="")

import numpy as np   # noqa: E402
from studio import (ai, auth, brain, config, ctx, db, fetch_model, gpu, hashtags, hinglish, hinglish_convert,   # noqa: E402
                    jobs, live, render, transcribe, whisper_engine)

fails = []


def check(n, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + n + (f"  {extra}" if extra and not ok else ""))
    ok or fails.append(n)


# ---------------------------------------------------------------- getting the model
check("Hinglish is a spoken language, run by Whisper", fetch_model.known("hi") and fetch_model.whisper("hi")
      and not fetch_model.whisper("en") and fetch_model.status("hi") == "missing")
try:
    fetch_model.ensure("hi", start=False)
    check("a video never starts the big download by itself", False)
except RuntimeError as e:
    check("a video never starts the big download by itself, and says where to add the model", "Speech models" in str(e), str(e))

page = SITE / hinglish.REPO / "resolve" / hinglish.REVISION
tiny_whisper.make(page)
base = SITE / hinglish.BASE_REPO / "resolve" / "main"
base.mkdir(parents=True)
(page / "tokenizer.json").replace(base / "tokenizer.json")      # the model's page has no word list of its own
folder = fetch_model.folder("hi")
work = folder.with_name(folder.name + ".download")
work.mkdir(parents=True)
whole = (page / "model.safetensors").read_bytes()
work_copy = DATA / "original"
work_copy.mkdir()
(work_copy / "model.safetensors").write_bytes(whole)
(work / "model.safetensors.part").write_bytes(whole[:100_000])     # a download that was cut off earlier
fetch_model.ensure("hi")
check("downloaded and converted", fetch_model.ready("hi") and fetch_model.status("hi") == "ready"
      and all((folder / n).is_file() for n in hinglish.NEEDS))
check("pinned to one version of the maker's page", any(f"/resolve/{hinglish.REVISION}/model.safetensors" in p for p, _ in asked))
check("a cut-off download carries on where it stopped", any(p.endswith("model.safetensors") and r == "bytes=100000-" for p, r in asked), str(asked))
check("the word list comes from the base model when the page has none", any(hinglish.BASE_REPO in p for p, _ in asked))
check("nothing half-made is left behind", sorted(x.name for x in folder.parent.iterdir()) == [folder.name],
      str(list(folder.parent.iterdir())))
conf = json.loads((folder / "config.json").read_text())
check("word-timing settings are the base model's when the page names none",
      conf["alignment_heads"] == [[2, 4], [2, 11], [3, 3], [3, 6], [3, 11], [3, 14]], str(conf.get("alignment_heads")))
check("the credit travels with the model", "Apache-2.0" in (folder / "SOURCE.txt").read_text())
check("it takes the 128 sound bands this model needs", json.loads((folder / "preprocessor_config.json").read_text())["feature_size"] == 128)

# a download that turns out to be damaged is thrown away, so the next try starts clean
bad_site = SITE / hinglish.REPO / "resolve" / hinglish.REVISION / "model.safetensors"
bad_site.write_bytes(b"not a model at all" * 20)
try:
    hinglish.install(folder.with_name("damaged"))
    check("a damaged download is refused", False)
except ValueError as e:
    check("a damaged download is refused, in words", "damaged" in str(e), str(e))
check("...and thrown away", not any("damaged" in x.name for x in folder.parent.iterdir()), str(list(folder.parent.iterdir())))
bad_site.write_bytes(whole)

# ---------------------------------------------------------------- the converted model computes what the original does
import ctranslate2   # noqa: E402
from tokenizers import Tokenizer   # noqa: E402
# the same numbers the saved file holds: some parts are saved less precisely than they were made
original = {k: v.astype(np.float32) for k, v in hinglish_convert.read_weights(work_copy / "model.safetensors").items()}
original = {"model." + k: v for k, v in original.items()}
sound = (np.random.default_rng(7).standard_normal((tiny_whisper.MELS, 3000)) * 0.5).astype(np.float32)
engine = ctranslate2.models.Whisper(str(folder), device="cpu", compute_type="float32")
features = ctranslate2.StorageView.from_array(np.ascontiguousarray(sound[None]))
theirs = np.array(engine.encode(features))[0]
ours = tiny_whisper.encode(original, sound)
check("the converted listening half gives the original's numbers", np.abs(theirs - ours).max() < 1e-4,
      f"largest difference {np.abs(theirs - ours).max()}")
words_of = Tokenizer.from_file(str(folder / "tokenizer.json"))
prompt = [words_of.token_to_id(t) for t in ("<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>")]
result = engine.generate(features, [prompt], beam_size=1, max_length=len(prompt) + 1, return_logits_vocab=True,
                         suppress_blank=False, suppress_tokens=[])[0]
theirs = np.array(result.logits[0][0]).reshape(-1)[:50257]
ours = tiny_whisper.next_scores(original, ours, prompt)[:50257]
check("...and so does the writing half, word for word", np.abs(theirs - ours).max() < 1e-4,
      f"largest difference {np.abs(theirs - ours).max()}")
del engine

# ---------------------------------------------------------------- the real speech engine reads it
from faster_whisper import WhisperModel   # noqa: E402
model = WhisperModel(str(folder), device="cpu", compute_type="int8")
rng = np.random.default_rng(3)
noise = (rng.standard_normal(16000 * 3) * 0.2).astype(np.float32)
segments, _info = model.transcribe(noise, language="en", beam_size=1, temperature=0.0, word_timestamps=True, vad_filter=False,
                                   max_new_tokens=20, compression_ratio_threshold=None, log_prob_threshold=None,
                                   no_speech_threshold=None)
segments = list(segments)
check("faster-whisper loads the converted model and times its words", segments and all(
    0 <= w.start <= w.end <= 31 for s in segments for w in s.words or []), str(segments)[:200])
del model

loud = (noise * 32000).clip(-32000, 32000).astype(np.int16)
got = transcribe.transcribe(loud, lang="hi")
check("the app writes Hinglish down in a process of its own", isinstance(got, list) and whisper_engine.device() == "cpu",
      str((got, whisper_engine.device())))
check("...which can be closed to free the memory", whisper_engine.release() and whisper_engine.device() == "")
check("silence never loads the model", transcribe.transcribe(np.zeros(16000 * 3, np.int16), lang="hi") == []
      and whisper_engine.device() == "")

# ---- a stand-in speech process: the graphics card fails part way, the processor finishes the job
STAND_IN = DATA / "stand_in.py"
STAND_IN.write_text('''
import json, os, sys
how = sys.argv[1]
def say(m): print(json.dumps(m), flush=True)
say({"ready": True, "device": "cuda" if how == "auto" else "cpu", "why": ""})
for line in sys.stdin:
    ask = json.loads(line)
    if ask.get("quit"): break
    if how == "auto": os._exit(3)
    say({"progress": 0.5})
    say({"words": [{"w": "yaar", "s": 1.0, "e": 2.4}, {"w": "kya", "s": 2.0, "e": 2.3}, {"w": "hua?", "s": 0.2, "e": 0.2}]})
''', encoding="utf-8")
real_command, real_device = whisper_engine._command, whisper_engine.DEVICE
whisper_engine._command = lambda folder_, how: [sys.executable, str(STAND_IN), how]
whisper_engine.DEVICE = "auto"
seen = []
got = transcribe.transcribe(loud, seen.append, lang="hi")
check("when the graphics card fails, the processor finishes the piece", [w["w"] for w in got] == ["hua?", "yaar", "kya"], str(got))
check("words come back in order, never overlapping, none too short to see",
      all(a["e"] <= b["s"] + 1e-9 for a, b in zip(got, got[1:])) and all(w["e"] - w["s"] >= 0.08 for w in got), str(got))
check("progress is passed on", 0.5 in seen and seen[-1] == 1.0, str(seen))
check("the person is told it ran on the processor", "processor" in whisper_engine.note())
whisper_engine.release()
whisper_engine._command, whisper_engine.DEVICE = real_command, real_device

# ---------------------------------------------------------------- the video pipeline
db.init()
user = auth.local_user().id
SPOKEN = [{"w": t, "s": float(i), "e": i + 0.8} for i, t in enumerate("arre yaar ye kya ho gaya bhai dekho".split(), 1)]
drawn, never = [], []


def fake_render(src, out, cid, clip, words, w, h, extras=None):
    Path(out).mkdir(parents=True, exist_ok=True)
    drawn.append([x["w"] for x in words])
    return {"file": "x.mp4", "cover": "x.jpg"}


render.render_clip = fake_render


def forbidden(name):
    return lambda *a, **k: never.append(name)


brain.listen, brain.fix_heard, brain.english_captions = forbidden("listen"), forbidden("fix_heard"), forbidden("english_captions")
brain.ask_ai = forbidden("ask_ai")
with ctx.as_user(user):
    job = jobs.create({"type": "file", "name": "hindi.mp4"}, {"lang": "hi"}, enqueue=False)
    check("a video can be marked as Hinglish", job["options"]["lang"] == "hi")
    src = Path(job["dir"]) / "source.mp4"
    src.write_bytes(b"x")
    clip = {"id": "clip01", "start": 0.5, "end": 10.0, "status": "queued", "version": 0, "hook": "Ye kya hua", "title": "t",
            "description": "", "hashtags": [], "score": 70}
    job.update(source_path=str(src), width=1920, height=1080, duration=12.0, clips=[clip], lang="hi")
    jobs.render_one(job, clip, SPOKEN)
check("with Gemini set up, a Hinglish clip's sound is still not sent, and no AI rewrites its words", never == [], str(never))
check("the captions are the speech model's words", drawn and drawn[-1] == [w["w"] for w in SPOKEN], str((drawn, clip.get("error"))))
check("...so nothing is marked as rough", clip["status"] == "done" and not clip.get("listen_error"), str(clip))

heard = []
brain.listen = lambda *a, **k: heard.append(1) or (_ for _ in ()).throw(RuntimeError("HTTP 429 limit"))
brain.english_captions = lambda words, *a, **k: words
brain.fix_heard = lambda words, *a, **k: words
transcribe.transcribe = lambda *a, **k: []
jobs._clip_sound = lambda *a: ((b"x", "audio/ogg"), None)
with ctx.as_user(user):
    other = jobs.create({"type": "file", "name": "english.mp4"}, {}, enqueue=False)
    clip2 = dict(clip, id="clip01", status="queued", version=0)
    other.update(source_path=str(src), width=1920, height=1080, duration=12.0, clips=[clip2], lang="en")
    jobs.render_one(other, clip2, SPOKEN)
check("an English video still goes to Gemini to be heard", heard == [1])
check("when Gemini can't listen, the clip is still made and the reason kept for the warning",
      clip2["status"] == "done" and clip2.get("listen_error"), str(clip2))
check("...and the page is given it", jobs.public(other)["clips"][0].get("listen_error"))

try:
    with ctx.as_user(user):
        live.start_session({"id": "c1", "name": "Test", "lang": "hi", "channel": "https://www.twitch.tv/someone"})
    check("live recording says Hinglish isn't there yet", False)
except ValueError as e:
    check("live recording says Hinglish isn't there yet", "Hinglish" in str(e), str(e))

made = hashtags.make("mujhe laga tha dekho dekho mujhe laga raha tha ye cricket cricket", title="")
check("Hindi filler words in Roman letters never become hashtags", "cricket" in made and not {"mujhe", "dekho", "laga", "raha"} & set(made),
      str(made))
prompt = brain._rules(15, 60, "[1] arre yaar", "hi")
check("the AI is told a Hindi video's transcript is Hinglish", "Hinglish: spoken Hindi" in prompt
      and "Hinglish: spoken Hindi" not in brain._rules(15, 60, "[1] hello", "en"))

# ---------------------------------------------------------------- Ollama
sent = []


class Reply:
    def __init__(self, status, data):
        self.status_code, self._data, self.text, self.headers = status, data, json.dumps(data), {}

    def json(self):
        return self._data


def fake_post(url, json=None, headers=None, timeout=None, **_k):  # noqa: A002
    sent.append((url, dict(json), timeout))
    if url.endswith("/api/generate"):
        return Reply(200, {})
    if json["model"] == "plain-model" and "think" in json:
        return Reply(400, {"error": '"plain-model" does not support thinking'})
    if json["model"] == "gone-model":
        return Reply(404, {"error": "model 'gone-model' not found"})
    return Reply(200, {"message": {"content": '{"items": ["ok"]}'}, "prompt_eval_count": 40, "eval_count": 5})


ai.httpx.post = fake_post
config.AI_PROVIDER = "ollama"
out = ai.call("qwen3.5:4b", "hello", brain.FIX_SCHEMA)
url, body, wait = sent[-1]
check("Ollama is spoken to in its own way", url == "http://127.0.0.1:11434/api/chat" and out == (["ok"], 40, 5), str((url, out)))
check("...with room for a long transcript, no thinking aloud, and the answer's shape held",
      body["options"]["num_ctx"] == 16384 and body["think"] is False and body["format"]["properties"]["items"]["type"] == "array", str(body))
check("...and patience for a laptop", wait >= 600)
ai.call("qwen3.5:4b", "x" * 60_000, brain.FIX_SCHEMA)
check("a longer transcript is given more room", sent[-1][1]["options"]["num_ctx"] == 24576, str(sent[-1][1]["options"]))
ai.call("qwen3.5:4b", "x" * 200_000, brain.FIX_SCHEMA)
check("...up to a limit a laptop can hold", sent[-1][1]["options"]["num_ctx"] == 32768, str(sent[-1][1]["options"]))
sent.clear()
check("a model with no thinking to turn off is asked again without that", ai.call("plain-model", "hi", brain.FIX_SCHEMA)[0] == ["ok"]
      and len(sent) == 2 and "think" not in sent[-1][1])
try:
    ai.call("gone-model", "hi", brain.FIX_SCHEMA)
    check("a model that isn't installed is said plainly", False)
except ai.AIError as e:
    check("a model that isn't installed is said plainly", "gone-model" in ai.explain(e, "ollama") or "404" in str(e), str(e))

sent.clear()
ai.httpx.post = lambda url, json=None, **k: (sent.append((url, dict(json), 0)),   # noqa: A002
                                             Reply(200, {"message": {"content": '{"found": false}'}, "prompt_eval_count": 9, "eval_count": 3}))[-1]
ai_models = ai.models
ai.models = lambda: ["qwen3.5:4b"]
check("a picture goes to Ollama the same way, with the same room, so the model isn't loaded afresh",
      ai.see("is there a camera?", b"jpeg") == ('{"found": false}', 9, 3) and sent[-1][0].endswith("/api/chat")
      and sent[-1][1]["options"]["num_ctx"] == 16384 and sent[-1][1]["messages"][0]["images"] == ["anBlZw=="], str(sent[-1:])[:300])
ai.models = ai_models

# ---------------------------------------------------------------- one graphics card, taking turns
check("Ollama on this computer: they take turns", gpu.taking_turns())
os.environ["REELRAPTOR_GPU_SHARE"] = "1"
check("...unless told the card has room for both", not gpu.taking_turns())
os.environ["REELRAPTOR_GPU_SHARE"] = ""
config.AI_BASE_URL = "http://192.168.1.50:11434/v1"
check("Ollama on another machine: nothing to share", not gpu.taking_turns())
config.AI_BASE_URL, config.AI_PROVIDER = "", "gemini"
check("any other AI: nothing to share", not gpu.taking_turns())
config.AI_PROVIDER = "ollama"
loaded = [{"name": "qwen3.5:4b"}]
gpu.httpx.get = lambda url, **k: Reply(200, {"models": list(loaded)})
sent.clear()
gpu.httpx.post = lambda url, json=None, **k: (sent.append((url, json)), loaded.clear(), Reply(200, {}))[-1]  # noqa: A002
with gpu.speech_turn():
    pass
check("before speech is written down, Ollama puts its model away",
      sent == [("http://127.0.0.1:11434/api/generate", {"model": "qwen3.5:4b", "keep_alive": 0})], str(sent))
closed = []
whisper_engine.device, whisper_engine.release = lambda: "cuda", lambda wait=True: closed.append(1) or True
with gpu.ai_turn():
    pass
check("before the AI is asked, the speech model leaves the graphics card", closed == [1])
whisper_engine.device = lambda: "cpu"
with gpu.ai_turn():
    pass
check("...but stays if it is on the processor", closed == [1])

web.shutdown()
print("\nALL PASS" if not fails else f"\n{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
