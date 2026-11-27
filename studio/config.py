"""All settings come from environment variables (or a .env file next to the project), so the same code runs
on a laptop and on a server. Nothing here is specific to one machine."""
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv():
    f = ROOT / ".env"
    if not f.exists():
        return
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()
env = os.environ.get


_kept: dict = {}


def _keep(key, make, seconds=60):
    """Settings read from files (keys, the Google client) are looked at once a minute, not on every request."""
    import time
    got = _kept.get(key)
    if not got or time.time() - got[0] > seconds:
        got = _kept[key] = (time.time(), make())
    return got[1]


def _secret(var: str, file_var: str, pattern: str = r"\S{16,}") -> str:
    """A secret given directly (VAR) or as a path to a file holding it (VAR_FILE)."""
    return _keep(("secret", var, file_var), lambda: _read_secret(var, file_var, pattern))


def _read_secret(var: str, file_var: str, pattern: str) -> str:
    if env(var):
        return env(var).strip()
    path = env(file_var)
    if path and Path(path).exists():
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
        m = re.search(pattern, text)
        return m.group(0) if m else text.strip().strip('"')
    return ""


# ---------------------------------------------------------------- where things live
# Everything Reel Raptor keeps is in one folder. Which one: REELRAPTOR_DATA in .env if it is set; otherwise the folder the
# owner chose in Settings, Storage (kept in storage.json); otherwise "data" inside Reel Raptor's own folder.
STORAGE_FILE = Path(env("REELRAPTOR_STORAGE_FILE") or ROOT / "storage.json")


def _move_folder(old: Path, new: Path) -> bool:
    """Move everything from the old folder into the new one. Done at start, before anything is open. True when
    nothing is left behind; anything that could not be moved stays where it was and is tried again next start."""
    import shutil
    if not old.is_dir() or old.resolve() == new.resolve():
        return True
    items = list(old.iterdir())
    if items:
        print(f"\n  Moving Reel Raptor's folder to {new} ({len(items)} things). This is done once and can take a while...", flush=True)
    done = True
    for item in items:
        target = new / item.name
        try:
            if target.exists() and item.is_dir():
                for sub in item.iterdir():           # the folder is already there (made empty, or half moved): fill it
                    if not (target / sub.name).exists():
                        shutil.move(str(sub), str(target / sub.name))
                if not any(item.iterdir()):
                    item.rmdir()
                else:
                    done = False
            elif not target.exists():
                shutil.move(str(item), str(target))
            else:
                done = False
        except OSError as e:
            print(f"  Could not move {item.name}: {e}", flush=True)
            done = False
    if done:
        try:
            old.rmdir()
        except OSError:
            pass
        print("  Moved.\n", flush=True)
    return done


def _data_folder():
    if env("REELRAPTOR_DATA"):
        return Path(env("REELRAPTOR_DATA")), "env"
    try:
        chosen = json.loads(STORAGE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        chosen = {}
    if not chosen.get("path"):
        return ROOT / "data", "default"
    new = Path(chosen["path"])
    try:
        new.mkdir(parents=True, exist_ok=True)
    except OSError:
        raise SystemExit(f"\n  Reel Raptor's folder is set to {new}, and that can't be reached right now.\n"
                         f"  Connect that drive and start Reel Raptor again, or delete {STORAGE_FILE} to go back to the\n"
                         f"  folder inside Reel Raptor (your videos and clips stay where they are).\n")
    if chosen.get("move_from"):
        if _move_folder(Path(chosen["move_from"]), new):
            STORAGE_FILE.write_text(json.dumps({"path": str(new)}, indent=1), encoding="utf-8")
    return new, "chosen"


DATA_DIR, DATA_FROM = _data_folder()
USERS_DIR = DATA_DIR / "users"          # users/<user id>/{creators,jobs,accounts}
MODELS_DIR = Path(env("REELRAPTOR_MODELS") or DATA_DIR / "models")
TMP_DIR = DATA_DIR / "tmp"
FONTS_DIR = DATA_DIR / "fonts"          # caption fonts, copied from studio/fonts so every server renders the same
# YouTube already has a word-by-word transcript of most videos. With this on, that is what the AI reads to find the
# clips (seconds instead of transcribing hours), and our own model is run only on the clips themselves.
YT_TRANSCRIPT = env("REELRAPTOR_YT_TRANSCRIPT", "1") != "0"
# YouTube often refuses servers in data centres ("sign in to confirm you're not a bot"). Cookies from a signed-in
# Optional: other addresses YouTube can be reached through when it refuses this machine (proxies you run yourself,
# comma separated, like http://10.0.0.4:8888). Tried in order after this machine's own ways. Empty: none.
YT_PROXIES = [p.strip() for p in env("REELRAPTOR_YT_PROXIES", "").split(",") if p.strip()]
# the compact model for processors; a machine with a graphics card sets REELRAPTOR_ASR_MODEL to the full-precision one
ASR_MODEL_NAME = env("REELRAPTOR_ASR_MODEL", "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8")
ASR_MODEL_DIR = MODELS_DIR / ASR_MODEL_NAME
# Arabic: NVIDIA's FastConformer, converted for Reel Raptor with tools/export_arabic_model.py. Downloaded only when asked for.
ASR_MODEL_AR = env("REELRAPTOR_ASR_MODEL_AR", "sherpa-onnx-nemo-fastconformer-ar-int8")
# The address names one fixed version of the file (a commit), not "the latest", and the file's fingerprint (SHA-256)
# is checked before it is unpacked, so what is downloaded can't change unless this code changes. A mirror set with
# REELRAPTOR_ASR_MODEL_AR_URL must hold the very same file; a different model needs its own REELRAPTOR_ASR_MODEL_AR_SHA256.
ASR_MODEL_AR_URL = env("REELRAPTOR_ASR_MODEL_AR_URL") or (
    "https://huggingface.co/madwezza/peakcut-arabic-speech/resolve/"
    f"3ae1fba562d68ce5299ea32659e5973cf464e034/{ASR_MODEL_AR}.tar.bz2")
ASR_MODEL_AR_SHA256 = (env("REELRAPTOR_ASR_MODEL_AR_SHA256")
                       or "033ac7d886b3a4f04f66f3b8959456d7f4aa28ad4dae9da96a9cc716448efff9").strip().lower()
DATABASE_URL = env("DATABASE_URL") or f"sqlite:///{(DATA_DIR / 'reelraptor.db').as_posix()}"
# Commercials and "be right back" screens are stitched into streams. A clip taken from one is worthless, so those
# seconds can be found and left out. It is off by default: it reads the whole video once, which is not free, and
# a video that is meant to be still must not lose its clips. REELRAPTOR_SKIP_STATIC=1 turns it on.
# The threshold is the mean luma difference between frames: under it, nothing moved.
SKIP_STATIC = env("REELRAPTOR_SKIP_STATIC", "0") == "1"
STATIC_THRESHOLD = float(env("REELRAPTOR_STATIC_THRESHOLD", "0.4"))
STATIC_MIN_SECONDS = float(env("REELRAPTOR_STATIC_MIN_SECONDS", "6"))
# How long one AI answer may take on a live stream. It is short on purpose: while the AI thinks, the
# recording carries on, so a slow answer costs a check, not the stream.
LIVE_AI_TIMEOUT = float(env("REELRAPTOR_LIVE_AI_TIMEOUT", "45"))

for d in (USERS_DIR, MODELS_DIR, TMP_DIR, FONTS_DIR):
    d.mkdir(parents=True, exist_ok=True)


def user_dir(uid: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_]{6,40}", uid or ""):
        raise ValueError("bad user id")
    return USERS_DIR / uid


# ---------------------------------------------------------------- the site
HOST = env("REELRAPTOR_HOST", "127.0.0.1")
PORT = int(env("REELRAPTOR_PORT") or "8765")
PUBLIC_URL = (env("REELRAPTOR_PUBLIC_URL") or f"http://127.0.0.1:{PORT}").rstrip("/")   # e.g. https://reelraptor.com
HTTPS = PUBLIC_URL.startswith("https://")
SESSION_DAYS = int(env("REELRAPTOR_SESSION_DAYS", "30"))
# Accounts are off by default: Reel Raptor opens straight into the dashboard, with no sign-in, which is what you want
# on your own computer. On a server that other people can reach, set REELRAPTOR_ACCOUNTS=1: everyone then signs up
# and signs in, and each person only sees their own videos.
ACCOUNTS = env("REELRAPTOR_ACCOUNTS", "0") == "1"
# With sign-in off, Reel Raptor only starts when it can be reached from this computer alone. To run it open on a network
# you trust (your home Wi-Fi, a private VPN), say so with REELRAPTOR_ALLOW_OPEN=1.
ALLOW_OPEN = env("REELRAPTOR_ALLOW_OPEN", "0") == "1"
# Who may create an account when sign-in is on. "list" (the default): only the addresses in REELRAPTOR_ALLOWED_EMAILS.
# "open": anyone who finds the site, who can then use your AI key. "closed": nobody new.
SIGNUPS = (env("REELRAPTOR_SIGNUPS") or "list").strip().lower()
ALLOWED_EMAILS = frozenset(e.strip().lower() for e in env("REELRAPTOR_ALLOWED_EMAILS", "").split(",") if e.strip())
# The two buttons along the top of the dashboard: the project's code, and where to follow its maker (feedback goes
# there too). Set either to an empty value to hide that button, or point them at your own pages in a fork.
REPO_URL = env("REELRAPTOR_REPO_URL", "https://github.com/imshahidraza/reel-raptor").strip()
FOLLOW_URL = env("REELRAPTOR_FOLLOW_URL", "").strip()

# ---------------------------------------------------------------- limits (per user, and for the whole server)
# Your own Reel Raptor has no limits unless you set them: 0 (the default) means "none" for every limit below. The
# machine still protects itself: new work waits while the processor, memory or disk are nearly full (load.py).
_NONE = 10 ** 7                      # what "no limit" becomes: far beyond anything real, and still a plain number


def _limit(name: str, default: str = "0"):
    v = float(env(name) or default)
    return _NONE if v <= 0 else v


MAX_UPLOAD_MB = int(_limit("REELRAPTOR_MAX_UPLOAD_MB"))              # the largest video file someone may upload
# A big file is sent in pieces of this size and joined here, because web servers and CDNs in front of the app
# refuse very large single requests (Cloudflare stops at 100 MB).
UPLOAD_PART_MB = max(5, int(env("REELRAPTOR_UPLOAD_PART_MB", "40")))
# The most videos that may ever run at once. How many actually run is decided by how busy the machine is (load.py).
JOB_WORKERS = int(env("REELRAPTOR_JOB_WORKERS") or max(2, os.cpu_count() or 4))
MAX_ACTIVE_JOBS_PER_USER = int(_limit("REELRAPTOR_MAX_JOBS_PER_USER", "5"))    # videos sent and worked on at once
MAX_LIVE_TOTAL = int(env("REELRAPTOR_MAX_LIVE") or max(4, 2 * (os.cpu_count() or 4)))   # ceiling; real load decides below it
MAX_LIVE_PER_USER = int(_limit("REELRAPTOR_MAX_LIVE_PER_USER"))     # streams one person records at once
# live clips are made by this many workers at once (one for everybody let clips wait past the buffer)
LIVE_RENDER_WORKERS = int(env("REELRAPTOR_LIVE_RENDER_WORKERS") or max(2, min(4, (os.cpu_count() or 4) // 4)))
MAX_VIDEO_HOURS = _limit("REELRAPTOR_MAX_VIDEO_HOURS")              # longest video (or chosen part of one) that is processed
MAX_LIVE_HOURS = _limit("REELRAPTOR_MAX_LIVE_HOURS")                # a recording stops by itself after this long
MAX_USER_GB = _limit("REELRAPTOR_MAX_USER_GB")                      # disk space one account may fill
MAX_CREATORS = int(_limit("REELRAPTOR_MAX_CREATORS"))               # creators one account may add
# 1 on a server with the recorder service (docker-compose.yml): live recordings run there and survive app updates
RECORDER = env("REELRAPTOR_RECORDER", "0") == "1"
# Whole videos and stream recordings are kept after their clips are made (as before). On a server short of disk,
# REELRAPTOR_KEEP_SOURCE=0 deletes each whole video once its clips are made: only the clips stay (each with a few
# seconds either side, so it can still be re-trimmed).
KEEP_SOURCE = env("REELRAPTOR_KEEP_SOURCE", "1") != "0"
# Tidying, for a server short on disk. Off by default: nothing of yours is deleted or re-encoded without asking.
# REELRAPTOR_TIDY=1: whole videos are deleted once their clips are made, and kept stretches above 1080p are made smaller.
TIDY = env("REELRAPTOR_TIDY", "0") == "1"
ALLOWED_SITES = tuple(s.strip().lower() for s in env(
    "REELRAPTOR_ALLOWED_SITES", "youtube.com,youtu.be,twitch.tv,kick.com").split(",") if s.strip())

# ---------------------------------------------------------------- AI (bring your own key: see studio/ai.py)
# These are the starting values. Whatever is saved from the dashboard (the AI page) is used instead.
AI_PROVIDER = env("REELRAPTOR_AI_PROVIDER", "gemini").strip().lower()            # gemini, openai, xai, groq, openrouter, anthropic, ollama, custom
AI_MODELS = [m.strip() for m in env("REELRAPTOR_AI_MODELS", "").split(",") if m.strip()]   # tried in this order
AI_BASE_URL = env("REELRAPTOR_AI_BASE_URL", "").rstrip("/")                      # only for "custom", or to override a provider's address
# Listening: once a clip is decided, the AI hears just that stretch of audio to set the exact cut and write the
# captions. Only with Gemini (the others can't take audio); with any other provider it is skipped. 0 turns it off.
LISTEN = env("REELRAPTOR_LISTEN", "1") == "1"
# Emoji on clip headings are drawn from this folder of pictures (one PNG per emoji, named by its code points, like
# 1f62d.png): Microsoft's Fluent Emoji 3D (MIT licence, studio/emoji/LICENSE), shipped with the code so every
# machine draws the same ones. An emoji missing from it is drawn from the machine's emoji font.
EMOJI_DIR = env("REELRAPTOR_EMOJI_DIR", "") or str(ROOT / "studio" / "emoji")


def ai_key() -> str:
    return _secret("REELRAPTOR_AI_KEY", "REELRAPTOR_AI_KEY_FILE", r"\S{8,}")


def ai_ready() -> bool:
    from . import ai
    return ai.ready()


# ---------------------------------------------------------------- account emails (see mailer.py)
SMTP_HOST = env("REELRAPTOR_SMTP_HOST", "")
SMTP_PORT = int(env("REELRAPTOR_SMTP_PORT", "587"))
SMTP_USER = env("REELRAPTOR_SMTP_USER", "")
MAIL_FROM = env("REELRAPTOR_MAIL_FROM", "")
CONTACT_EMAIL = env("REELRAPTOR_CONTACT_EMAIL", "")
LEGAL_NAME = env("REELRAPTOR_LEGAL_NAME", "")            # the business that runs Reel Raptor, for the legal pages
LEGAL_COUNTRY = env("REELRAPTOR_LEGAL_COUNTRY", "")      # whose law applies, for the terms
# Set to 1 on a public site with email set up: password sign-ups must then confirm their address before clipping.
VERIFY_EMAIL = env("REELRAPTOR_VERIFY_EMAIL", "0") == "1"


def smtp_password() -> str:
    return _secret("REELRAPTOR_SMTP_PASSWORD", "REELRAPTOR_SMTP_PASSWORD_FILE", r"\S{4,}")


# ---------------------------------------------------------------- Google (sign in with Google, and connecting YouTube)
def google_client() -> tuple:
    """(client id, client secret). Either GOOGLE_CLIENT_ID/SECRET, or GOOGLE_CLIENT_FILE = the JSON Google lets you download."""
    return _keep("google", _read_google_client)


def _read_google_client() -> tuple:
    if env("GOOGLE_CLIENT_ID") and env("GOOGLE_CLIENT_SECRET"):
        return env("GOOGLE_CLIENT_ID").strip(), env("GOOGLE_CLIENT_SECRET").strip()
    path = env("GOOGLE_CLIENT_FILE")
    if path and Path(path).exists():
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            web = data.get("web") or data.get("installed") or {}
            return web.get("client_id", ""), web.get("client_secret", "")
        except ValueError:
            pass
    return "", ""


# ---------------------------------------------------------------- video
MAX_SOURCE_HEIGHT = 1080
OUT_W, OUT_H, OUT_FPS = 1080, 1920, 30


# The release people are told about: the Updates page (web/index.html WN_VER is the same string), the "new version"
# note an open page shows when it is older than this, and, when switched on, a bell notice every account gets once.
RELEASE = "1.0.0"
RELEASE_NOTICE = env("REELRAPTOR_RELEASE_NOTICE", "0") == "1"

# https served by Reel Raptor itself, without a web server in front: both files set, and the site answers on https.
# Meta only sends people back to https addresses after they connect Instagram. Leave empty for plain http.
SSL_CERT = env("REELRAPTOR_SSL_CERT", "")
SSL_KEY = env("REELRAPTOR_SSL_KEY", "")
