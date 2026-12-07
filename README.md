# Basic voice agent

Talk into your mic and a local Ollama model (`qwen3-vl:2b-instruct` by default in `.env`) answers out loud. Everything runs on your Mac: no API key, no internet needed after setup.

- Speech-to-text: faster-whisper, running locally (no key needed)
- Brain: Ollama on `localhost:11434` (streamed sentence by sentence); change the model with `OLLAMA_MODEL=llama3.2` in `.env`
- Text-to-speech: the built-in macOS `say` command

## Website (recommended)

```bash
.venv/bin/python server.py
```

Then open http://localhost:8000 in Chrome or Safari and allow the microphone.
Tap the mic (or press Space) and talk; it stops listening when you pause, shows the
conversation, and speaks replies with your Mac's voices. Settings let you pick the
voice and speed, turn off auto-stop or speech, and clear the chat. You can also type.

### Choosing the voice

The menu bar at the top has a **Woman / Man** switch and a voice menu listing every
English voice on this Mac with its accent. Picking one plays a short sample. You can
also say "man's voice", "woman's voice" or "change voice". More voices can be added in
System Settings > Accessibility > Spoken Content > System Voice > Manage Voices.

### Summarize a web page

Paste a link (or say "summarize example dot com") and Remo reads the page and
sums it up out loud. Ask follow-up questions about it afterwards. Pages that need
a login or JavaScript to show their text can't be read.

### Read an image

Click the picture button next to the message box, paste an image (Cmd+V), or drag
one onto the window, then press send (you can add a note or just send it). Up to
four images at a time. Ask anything about it ("what's in this photo?"), or send it
with no note for a short description.

Two local models share the work:

- `qwen3-vl:2b-instruct` (1.9 GB) is the main model: it chats and understands pictures.
  Set `OLLAMA_MODEL=qwen3-vl:2b-instruct` in `.env`.
- `glm-ocr:bf16` (2.7 GB, optional) reads text exactly. Requests that mention
  reading, text, a table or a formula go to it. Change it with `OLLAMA_OCR_MODEL`.

```bash
ollama pull qwen3-vl:2b-instruct
ollama pull glm-ocr:bf16
```

### Create a picture

Type or say "draw a lighthouse at sunset", "create an image of a cat in space" or
"design a logo for a coffee shop". Remo makes a 768×768 picture on your Mac and
shows it with a Download button. Every picture is also saved in the `generated/`
folder.

This uses **FLUX.2 Klein 4B** (6-bit, 6.6 GB) through
[mflux](https://github.com/filipstrand/mflux), which runs it natively on Apple
Silicon. Ollama removed image generation in 2026, so the model runs inside the
Remo server instead. One-time setup:

```bash
.venv/bin/hf download mflux-community/flux2-klein-4b-mflux-q6
```

The model loads on the first picture and is freed after 10 idle minutes. Settings
in `.env`: `IMAGE_SIZE` (default 768; 1024 is sharper but slower), `IMAGE_MODEL`
(e.g. `mflux-community/flux2-klein-4b-mflux-q4`, 4.6 GB and a bit faster) and
`IMAGE_UNLOAD_MINUTES`.

### Voice control

Turn on **Hands-free conversation** in Settings (or say "hands free on") and Remo
starts listening again after every reply, so you never need to click. Say "goodbye"
to stop. Commands, spoken or typed (you can start with "Remo, ..."):

stop · repeat that · new conversation · speak faster / slower · mute / unmute ·
open / close settings · hands free on · goodbye · what can you do?

Anything longer than six words is treated as a question, not a command.

**Interrupt by talking** (Settings, or say "interrupt on"): while Remo is speaking,
just start talking and it stops and listens. Use headphones, otherwise the mic
hears Remo's own voice and it interrupts itself.

- `server.py`: web server (speech-to-text + talks to Ollama)
- `web/`: the page (`index.html`, `style.css`, `app.js`)

## Clap to open Remo

```bash
.venv/bin/python clap_launcher.py
```

Leave it running, then clap twice to open Remo in your browser (it starts the
server first if it isn't running). Options: `--claps 1` for a single clap,
`--sensitivity 1.5` for soft claps or `0.7` if it triggers by mistake, and
`--calibrate` to see how loud your claps are. It ignores talking and music: a
clap has to be short, sharp, hiss-like and come out of a quiet moment.

## Terminal version



1. Make sure Ollama is running (open the Ollama app, or `ollama serve`).
2. Run it:

```bash
.venv/bin/python voice_agent.py
```

Press Enter to start talking, Enter again to stop. Type `q` to quit.
The first run downloads the speech model (~150 MB) and macOS will ask for microphone access.

Options: `--text` (type instead of talk), `--mute` (no audio), `--voice Samantha`, `--whisper-model small.en` (more accurate, slower).

To reinstall dependencies: `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt`
