![Reel Raptor: Hunt. Cut. Create.](web/brand/banner.png)

# Reel Raptor

Turn long videos and live streams into captioned vertical clips. Reel Raptor runs on your own computer or server,
with your own AI key or a model on your own machine.

Built on the open-source [PeakCut](https://github.com/haziqahmedqasmi/peakcut) project (MIT licence). See
[What changed from PeakCut](#what-changed-from-peakcut) and [Credits](#credits).

## What it does

- **Clips from videos.** Upload a file or paste a YouTube, Twitch or Kick link. The speech is written out, an AI
  picks the moments worth watching, and each one is cut to 9:16.
- **Captions and headlines.** Word-by-word captions, a headline on top, ready-made styles and your own.
- **Hinglish.** Hindi speech with English mixed in, written in Roman letters by a model on your computer
  ([set it up](#hinglish-captions-on-your-computer)).
- **Live clipping.** Records a stream as it runs and clips it before it ends.
- **A workspace per creator.** Channels, clip settings, posting rules and activity for each one.
- **Posting and scheduling.** YouTube, Instagram and TikTok, through developer apps you register yourself
  ([one-time setup](DEPLOY.md#connecting-youtube-instagram-and-tiktok)).
- **Your choice of AI.** Gemini, OpenAI, Claude, Grok, Groq, OpenRouter and others, Ollama, LM Studio, or any
  address that speaks the OpenAI chat format. A working AI is needed to make clips.

## Where this version stands

| | |
|---|---|
| Version | 1.1 |
| Speech on your own machine | English, Arabic and Hinglish (Hindi in Roman letters) |
| Hinglish on your own machine | New. Accuracy and speed have not been measured yet. Videos only, not live recording |
| Next | A new interface in Next.js |

## Run it on Windows 11

1. Install the tools once. Open **PowerShell** and run these one at a time, then close PowerShell and open it again:

```powershell
winget install Python.Python.3.12
```

```powershell
winget install Git.Git
```

```powershell
winget install Gyan.FFmpeg
```

2. Get Reel Raptor into a short folder that stays put (long folder paths stop the speech model from loading):

```powershell
git clone https://github.com/imshahidraza/Reel-Raptor C:\reelraptor
```

```powershell
cd C:\reelraptor
```

Downloaded the zip file? Unzip it to `C:\reelraptor` and run `cd C:\reelraptor` instead.

3. Set it up once:

```powershell
py -3.12 -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

4. Start it, now and every time after:

```powershell
.venv\Scripts\python -m studio.server
```

The first start downloads the English speech model (about 480 MB). Then open http://127.0.0.1:8765. There is no
sign-in on your own computer. Keep the PowerShell window open while you use it; `Ctrl+C` stops it.

For Hindi videos, see [Hinglish captions](#hinglish-captions-on-your-computer).

### Mac or Linux

You need Python 3.11, 3.12 or 3.13, Git and `ffmpeg` (`brew install ffmpeg` or `sudo apt install ffmpeg`).

```bash
git clone https://github.com/imshahidraza/Reel-Raptor ~/reelraptor && cd ~/reelraptor
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m studio.server
```

## Choose your AI

Open the **AI** page (the AI card at the bottom of the sidebar).

### With an API key

Pick the service, paste your key, press **Find models**, choose one, then **Save and test**. The key stays in the
data folder on your machine.

### With Ollama (no key)

1. Install [Ollama](https://ollama.com) and download a model, for example `ollama pull qwen3.5:4b`. Any chat model
   you have downloaded can be chosen.
2. On the AI page pick **Ollama**, press **Find models**, choose your model, then **Save and test**.

Reel Raptor asks Ollama for room for 16,000 tokens (more for a very long transcript), so there is no setting to
change in the Ollama app. `REELRAPTOR_OLLAMA_CONTEXT` changes the figure.

`ollama ps` shows whether the model fits on your graphics card. If part of it runs on the processor, it is slower:
use a smaller model. On an 8 GB card, start with a model whose download is about 5 GB or less.

A small model on your own computer may pick weaker moments and write plainer titles than a large cloud model. Try
the same video with each and compare.

### Settings in a file

On a server, the same choices can go in `.env`. What is saved in the dashboard wins.

```ini
REELRAPTOR_AI_PROVIDER=gemini
REELRAPTOR_AI_MODELS=gemini-2.5-flash
REELRAPTOR_AI_KEY=your-key-here
```

| `REELRAPTOR_AI_PROVIDER` | Service | Where to get a key |
|---|---|---|
| `gemini` | Google Gemini | https://aistudio.google.com/apikey |
| `openai` | OpenAI | https://platform.openai.com/api-keys |
| `xai` | Grok (xAI) | https://console.x.ai |
| `groq` | Groq | https://console.groq.com/keys |
| `openrouter` | OpenRouter (many models, one key) | https://openrouter.ai/keys |
| `anthropic` | Claude | https://console.anthropic.com |
| `deepseek` | DeepSeek | https://platform.deepseek.com/api_keys |
| `mistral` | Mistral | https://console.mistral.ai/api-keys |
| `together`, `fireworks`, `cerebras`, `nvidia` | Hosted open models | each service's own site |
| `moonshot`, `qwen` | Kimi, Qwen | each service's own site |
| `lmstudio` | A model on your own machine, no key | https://lmstudio.ai |
| `ollama` | A model on your own machine, no key | https://ollama.com |
| `custom` | Any OpenAI-compatible address: also set `REELRAPTOR_AI_BASE_URL` | |

- `REELRAPTOR_AI_MODELS` is the model id exactly as the service names it. Several ids separated by commas are tried
  in order.
- You pay a cloud AI service directly for what you use. The **AI** page shows requests and tokens for each video.

### Hinglish captions on your computer

[Whisper-Hindi2Hinglish-Apex](https://huggingface.co/Oriserve/Whisper-Hindi2Hinglish-Apex) by Oriserve writes Hindi
speech, with the English mixed into it, in Roman letters.

1. Add the model once, in **Settings, Speech models**, or in PowerShell:

```powershell
.venv\Scripts\python -m studio.fetch_model hi
```

It downloads up to 3.2 GB, needs about 6 GB of free space while it is prepared, and carries on where it stopped if
the connection drops.

2. When you add a video, open **Options** and choose **Hinglish** under Spoken language. A YouTube video that YouTube
   marks as Hindi uses it by itself once the model is added.

For these videos the captions are the model's words as it wrote them. No sound is sent to Gemini, and no AI rewrites
the captions. The AI you chose still reads the transcript to pick moments and write titles. To compare with Gemini's
listening, upload the same video as a file with **English** (the default) chosen.

An NVIDIA graphics card is used when there is one. If it can't be used, the processor does the work more slowly, and
the video says so. When Ollama runs on the same computer, the two take turns on the graphics card. Set
`REELRAPTOR_GPU_SHARE=1` if your card has room for both at once.

Live recordings don't use this model yet.

### What leaves your computer

Speech is written out on your own machine. A cloud AI service receives text from your video, and may be sent still
frames from it to find the face camera. Gemini can also be sent short pieces of audio, to set the cut and the
captions (not for videos written down by the Hinglish model). With Ollama or LM Studio on the same computer, the AI
work stays on your computer.

If Gemini can't listen to a clip (a limit was reached, say), the clip is still made from the rough transcript and is
marked **Rough captions**. Add the video again later to try again.

### Videos in Arabic

Add the Arabic speech model once in **Settings, Speech models** (about 107 MB), or choose **Arabic** under Options
when adding a video. Set a creator's language on their Setup page so live recordings use it too. Captions on the
clips are in English unless you pick another caption language.

## Settings

Everything is set through environment variables, normally in a `.env` file next to this README.
[`.env.example`](.env.example) lists every setting with a short explanation. The ones that matter first:

| Setting | What it is for |
|---|---|
| `REELRAPTOR_AI_PROVIDER`, `REELRAPTOR_AI_MODELS`, `REELRAPTOR_AI_KEY` | The AI that picks clips and writes titles (or set it in the dashboard) |
| `REELRAPTOR_ACCOUNTS` | `1` makes everyone sign in. Use it on any server other people can reach |
| `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET` | Optional: Sign in with Google, and connecting YouTube |
| `REELRAPTOR_SMTP_*`, `REELRAPTOR_MAIL_FROM` | Optional: confirmation and password emails |
| `REELRAPTOR_DATA` | Where videos, clips and the database are kept (default `./data`) |

`.env`, the `secrets/` folder and all user data are ignored by git. Keep keys there, never in the code.

## Admins

This only matters with accounts switched on (`REELRAPTOR_ACCOUNTS=1`); without them you are the owner and can do
everything. An account is an admin only when the database says so. No email address is special in the code and no web request
can change a role. Do it on the machine that runs Reel Raptor:

```bash
python -m studio.admin grant you@example.com
```

`revoke` and `list` work the same way. The admin dashboard is at `/admin` and answers "not found" to everyone else.

## How it is built

| Part | What it is |
|---|---|
| `studio/` | The server: FastAPI, the clip pipeline, live recording, accounts |
| `studio/ai.py` | The only file that talks to an AI service |
| `web/` | The pages: landing, sign-in, the app, the admin dashboard (HTML, CSS and JavaScript, no build step) |
| `tests/` | Tests that run against a throwaway copy of the app |
| `deploy/`, `Dockerfile`, `docker-compose.yml` | One-server setup with PostgreSQL and HTTPS |

Video work is done with `ffmpeg` and `yt-dlp`. Speech is written out with `sherpa-onnx` (English, Arabic) and
`faster-whisper` (Hinglish). [AGENTS.md](AGENTS.md) is a short map of the code.

## Where your videos and clips are kept

Everything Reel Raptor keeps is in one folder: videos, clips, recordings, creators, settings and the speech model. By
default it is the `data` folder inside Reel Raptor. **Settings, Storage** shows the folder and how much room its drive
has, opens it in one click, and lets you move it to another drive: choose the new folder, and Reel Raptor moves
everything there the next time it starts. If the drive is nearly full, Reel Raptor says so and stops taking new videos
until there is room. (`REELRAPTOR_DATA` in `.env` still works and takes priority.)

## Updating

With a git install, run `git pull` and `.venv\Scripts\python -m pip install -r requirements.txt` in the Reel
Raptor folder, then start it again. Reel Raptor also checks its GitHub repository for new commits and shows a notice
in the dashboard (`REELRAPTOR_UPDATE_CHECK=0` turns that off).

## Deploy

[DEPLOY.md](DEPLOY.md) walks through a single server with Docker: the app, PostgreSQL, and Caddy for HTTPS.

```bash
docker compose up -d --build
```

## How it behaves under load

- The page asks the server one small question every few seconds. When nothing has changed, the answer comes
  straight from memory.
- Each person's videos wait in their own line and the lines take turns, so one person cannot hold everyone up.
- The server measures its own processor, memory and disk every second. Extra videos and recordings start only
  while there is room, wait briefly when it is nearly full, and continue the moment it frees up.
- There are no limits on upload size, video length, recordings, creators or storage unless you set them in
  `.env`. Five videos can be sent at once. Request sizes are always capped, so junk can't fill the memory.

## Tests

```bash
python tests/run.py
```

This starts a copy of the app on a spare port with an empty temporary data folder and removes it afterwards. It needs
no keys and never touches real data. The `no limits by default` check needs the speech model: set
`REELRAPTOR_MODELS` to the folder that holds it. In our Linux test run one check of the Arabic model download
fails, as it also does in unmodified PeakCut.

## Security

- With sign-in off, Reel Raptor listens on this computer only and refuses to start if opened to a network.
- With accounts on, new sign-ups are limited to the addresses you list (`REELRAPTOR_ALLOWED_EMAILS`), unless you
  set `REELRAPTOR_SIGNUPS=open`.
- Passwords are stored as salted scrypt hashes. Session cookies are HTTP-only.
- A saved AI key is only ever sent to the service and address it was saved for.
- Found a problem? Report it privately through the repository's security advisories.

## Using it responsibly

Clip videos you made, or have permission to use. You are responsible for the rights to what you download, clip and
post, and for following the terms of the sites you fetch from and post to.

## What changed from PeakCut

Reel Raptor started from PeakCut at commit
[`604b7af`](https://github.com/haziqahmedqasmi/peakcut/commit/604b7afd16e907b079b234064c3554a8b472ff32). The clip
pipeline, live recording, posting and most of the dashboard come from PeakCut.

Changes in version 1.1:

- Hinglish speech recognition on your own computer, with its model download and conversion, run in a separate process.
- Ollama is called through its own API with room for long transcripts, and shares the graphics card by turns.
- Clips that Gemini couldn't listen to are marked, with the reason.
- Fixed unreadable step labels in the tour.

Changes in version 1.0:

- New name, logo, colours, typography, landing page and email design.
- Replaced the animated background code with plain CSS.
- A saved AI key is no longer sent to a different service or address.
- The server refuses to run without sign-in on an open network.
- Sign-up is limited to listed email addresses by default; the Docker setup has accounts on.
- Updated `yt-dlp` and `pillow`. Python 3.11 or newer is now required.

## Twitch ads and refused YouTube videos

Both of these come from PeakCut and work the same way here:

- Twitch ad breaks are left out of live recordings (`studio/adskip.py`).
- When YouTube refuses a video, the app offers a **Download video** button that opens `ssyoutube.com`, a download
  site run by someone else. Reel Raptor has no control over what that site shows.

Skipping ads and downloading videos this way can break Twitch's and YouTube's terms. Use them only where you have
the right to.

## Credits

| What | Source | Licence |
|---|---|---|
| Original application | [PeakCut](https://github.com/haziqahmedqasmi/peakcut) contributors | MIT |
| English speech model | NVIDIA Parakeet TDT 0.6b v2 | CC-BY-4.0 |
| Arabic speech model | NVIDIA FastConformer Arabic, converted for sherpa-onnx (`tools/export_arabic_model.py`) | CC-BY-4.0 |
| Hinglish speech model | [Whisper-Hindi2Hinglish-Apex](https://huggingface.co/Oriserve/Whisper-Hindi2Hinglish-Apex) by Oriserve, converted on your computer to another file format at 16-bit precision | Apache-2.0 |
| Hinglish speech engine | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and [CTranslate2](https://github.com/OpenNMT/CTranslate2) | MIT |
| Graphics card library on Windows | NVIDIA cuBLAS, installed by pip | NVIDIA's own licence |
| Face detection model | [YuNet](studio/models/LICENSE-yunet.txt) by Shiqi Yu | MIT |
| Caption emoji | [Microsoft Fluent Emoji](studio/emoji/LICENSE) | MIT |
| Caption fonts | In `studio/fonts/`, with each licence text beside them | SIL OFL 1.1 or Apache 2.0 |
| Interface icons | [Phosphor Icons](https://phosphoricons.com) | MIT |
| Page fonts | Anton and Geist, loaded from Google Fonts | SIL OFL 1.1 |
| Logo wordmark | Letter shapes from Carlito | SIL OFL 1.1 |

Names and logos of YouTube, Twitch, Kick, Instagram, TikTok and the AI services belong to their owners.

## Licence

[MIT](LICENSE). The original copyright line belongs to the PeakCut contributors and stays with the code.
