"""Basic voice agent: talk into your mic, a local Ollama model answers out loud.

Pipeline:  microphone -> faster-whisper (local speech-to-text)
           -> local Ollama model (streaming) -> macOS `say` (text-to-speech)

Run:  python voice_agent.py           # voice mode (press Enter to talk)
      python voice_agent.py --text    # type instead of speaking (no mic needed)
"""

from __future__ import annotations

import argparse
import queue
import re
import shutil
import subprocess
import sys
import json
import os
import threading
import urllib.error
import urllib.request

from dotenv import load_dotenv

load_dotenv()

ASSISTANT_NAME = os.getenv("ASSISTANT_NAME", "Remo")
MODEL = os.getenv("OLLAMA_MODEL", "hari-assistant")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
# Keep the model in memory between questions (Ollama unloads it after 5 idle
# minutes by default, and reloading costs a few seconds on the next question).
KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "60m")
# One fixed context size for every request: changing it makes Ollama reload the
# model (slow). 8192 leaves room for a shared web page.
NUM_CTX = 8192
MAX_REPLY_TOKENS = 200  # roughly 150 words: plenty for a spoken answer
SAMPLE_RATE = 16_000  # Whisper expects 16 kHz mono
SYSTEM_PROMPT = (
    f"You are {ASSISTANT_NAME}, a friendly voice assistant. If asked your name, "
    f"say you are {ASSISTANT_NAME}. Your replies are read aloud by a "
    "text-to-speech engine, so answer in plain conversational sentences: no "
    "markdown, bullet points, code blocks, emoji, or URLs. Keep answers short "
    "(one to three sentences) unless the user asks for more detail."
)

# A sentence ends at . ! ? followed by whitespace; we speak each one as soon
# as it has streamed in, so the user hears the start of the answer early.
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
# For the very first chunk we don't wait for a whole sentence: once a clause
# (ending in , ; or :) is long enough, start speaking it right away.
CLAUSE_END = re.compile(r"(?<=[,;:])\s+")
FIRST_CHUNK_MIN_CHARS = 25


# --------------------------------------------------------------------------- #
# Text-to-speech
# --------------------------------------------------------------------------- #
class Speaker:
    """Speaks queued sentences one after another on a background thread."""

    def __init__(self, voice: str | None = None, enabled: bool = True):
        self.enabled = enabled and shutil.which("say") is not None
        self.voice = voice
        self._q: queue.Queue[str | None] = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def say(self, text: str) -> None:
        text = text.strip()
        if text and self.enabled:
            self._q.put(text)

    def wait(self) -> None:
        self._q.join()

    def _run(self) -> None:
        while True:
            text = self._q.get()
            try:
                cmd = ["say"] + (["-v", self.voice] if self.voice else []) + [text]
                subprocess.run(cmd, check=False)
            finally:
                self._q.task_done()


# --------------------------------------------------------------------------- #
# Speech-to-text
# --------------------------------------------------------------------------- #
class Listener:
    """Records from the default mic between two Enter presses, then transcribes."""

    def __init__(self, model_size: str = "base.en"):
        import numpy as np  # noqa: F401  (imported here so --text mode needs no audio deps)
        import sounddevice  # noqa: F401
        from faster_whisper import WhisperModel

        print(f"Loading speech-to-text model '{model_size}' (first run downloads it)...")
        self.model = WhisperModel(model_size, device="cpu", compute_type="int8")

    def listen(self) -> str | None:
        import numpy as np
        import sounddevice as sd

        cmd = input("\n[Enter] to talk, or type q + Enter to quit: ").strip().lower()
        if cmd in {"q", "quit", "exit"}:
            return None

        chunks: list[np.ndarray] = []

        def on_audio(indata, frames, time_info, status):
            chunks.append(indata.copy())

        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=on_audio):
            input("Listening... press Enter when you're done.")

        if not chunks:
            return ""
        audio = np.concatenate(chunks).flatten()
        if len(audio) < SAMPLE_RATE * 0.3:  # under 0.3 s: nothing useful
            return ""

        # beam_size=1 (greedy) is faster and just as accurate for short commands.
        segments, _ = self.model.transcribe(audio, language="en", vad_filter=True, beam_size=1)
        return " ".join(seg.text.strip() for seg in segments).strip()


class TypedInput:
    """Keyboard stand-in for the Listener, for testing without a mic."""

    def listen(self) -> str | None:
        try:
            text = input("\nYou (q to quit): ").strip()
        except EOFError:
            return None
        return None if text.lower() in {"q", "quit", "exit"} else text


# --------------------------------------------------------------------------- #
# Local model (Ollama's native chat API, streamed)
# --------------------------------------------------------------------------- #
class OllamaError(Exception):
    pass


_capabilities: dict[str, list[str]] = {}


def model_capabilities(model: str) -> list[str]:
    """What an Ollama model can do, e.g. ["completion", "vision", "thinking"]. [] if unknown."""
    if model not in _capabilities:
        try:
            req = urllib.request.Request(OLLAMA_URL + "/api/show", data=json.dumps({"model": model}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                _capabilities[model] = json.load(r).get("capabilities", [])
        except Exception:
            return []                    # not installed or Ollama not running: ask again next time
    return _capabilities[model]


def without_thinking(body: dict) -> dict:
    """Models like Qwen3 "think" silently before answering, which makes spoken replies
    start much later. Turn that off for the models that support it."""
    if "thinking" in model_capabilities(body.get("model", MODEL)):
        body["think"] = False
    return body


class Brain:
    """Keeps the conversation and streams the model's replies."""

    def __init__(self):
        self.messages: list[dict] = []

    def _post(self, path: str, body: dict):
        req = urllib.request.Request(
            OLLAMA_URL + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            return urllib.request.urlopen(req, timeout=120)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            if e.code == 404:
                raise OllamaError(f"Ollama has no model '{body.get('model', MODEL)}'. Run `ollama list` "
                                  "and set OLLAMA_MODEL=... in .env.")
            raise OllamaError(f"Ollama error {e.code}: {detail}")
        except urllib.error.URLError:
            raise OllamaError(f"Can't reach Ollama at {OLLAMA_URL}. Open the Ollama app (or run `ollama serve`) and try again.")

    def warm_up(self) -> None:
        """Load the model into memory now, so the first answer isn't slow."""
        with self._post("/api/chat", {"model": MODEL, "messages": [], "keep_alive": KEEP_ALIVE,
                                       "options": {"num_ctx": NUM_CTX}}) as r:
            r.read()

    def reply(self, user_text: str, on_sentence) -> str:
        self.messages.append({"role": "user", "content": user_text})

        buffer = ""
        full_text = ""
        spoke_first = False
        body = without_thinking({
            "model": MODEL,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + self.messages,
            "stream": True,
            "keep_alive": KEEP_ALIVE,
            "options": {"num_ctx": NUM_CTX, "num_predict": MAX_REPLY_TOKENS},
        })
        with self._post("/api/chat", body) as stream:
            for line in stream:
                if not line.strip():
                    continue
                event = json.loads(line)
                if "error" in event:
                    raise OllamaError(event["error"])
                text = event.get("message", {}).get("content", "")
                if text:
                    print(text, end="", flush=True)
                    full_text += text
                    buffer += text
                    pattern = SENTENCE_END
                    if not spoke_first and len(buffer) >= FIRST_CHUNK_MIN_CHARS and not SENTENCE_END.search(buffer):
                        pattern = CLAUSE_END
                    parts = pattern.split(buffer)
                    for piece in parts[:-1]:
                        on_sentence(piece)
                        spoke_first = True
                    buffer = parts[-1]
                if event.get("done"):
                    break
        print()
        on_sentence(buffer)

        self.messages.append({"role": "assistant", "content": full_text})
        return full_text


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Basic local voice agent (Ollama)")
    parser.add_argument("--text", action="store_true", help="type instead of using the mic")
    parser.add_argument("--mute", action="store_true", help="don't speak replies out loud")
    parser.add_argument("--voice", default=None, help="macOS voice name, e.g. Samantha (see `say -v ?`)")
    parser.add_argument("--whisper-model", default="base.en", help="tiny.en, base.en, small.en, ...")
    args = parser.parse_args()

    brain = Brain()
    # Load the language model in the background while Whisper loads.
    warm = threading.Thread(target=lambda: _quietly(brain.warm_up), daemon=True)
    warm.start()
    listener = TypedInput() if args.text else Listener(args.whisper_model)
    speaker = Speaker(voice=args.voice, enabled=not args.mute)
    warm.join()

    print(f"{ASSISTANT_NAME} is ready ({MODEL}). Start talking!")
    while True:
        heard = listener.listen()
        if heard is None:
            break
        if not heard:
            print("(didn't catch anything, try again)")
            continue
        if not args.text:
            print(f"You: {heard}")

        print(f"{ASSISTANT_NAME}: ", end="", flush=True)
        try:
            brain.reply(heard, speaker.say)
        except OllamaError as e:
            sys.exit(f"\n{e}")
        speaker.wait()  # don't start listening while it's still talking

    print("Bye!")


def _quietly(fn) -> None:
    """Run fn, ignoring errors (the real request will report them clearly)."""
    try:
        fn()
    except Exception:
        pass


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nBye!")
