"""Clap twice to open Remo.

Listens to the microphone in the background. When it hears two claps in a row
it makes sure the web server is running (starting it if needed) and opens
http://localhost:8000 in your browser.

Run:   .venv/bin/python clap_launcher.py              # double clap (default)
       .venv/bin/python clap_launcher.py --claps 1    # single clap (more false alarms)
       .venv/bin/python clap_launcher.py --calibrate  # show sound levels to tune sensitivity
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
BLOCK = 512                      # 32 ms per block
URL = "http://localhost:8000"
HERE = Path(__file__).parent


class ClapDetector:
    """Finds claps in a stream of audio blocks.

    A clap must pass four tests:
      1. Sudden and loud: far above the background noise.
      2. Out of silence: the moment just before it was fairly quiet
         (inside a sentence it never is).
      3. Hiss-like: most of its energy is in high tones, while a voice is
         mostly low tones (vowels).
      4. Short: it has died away within ~150 ms; speech and music keep going.
    """

    HIGH_HZ = 1500

    def __init__(self, sensitivity: float = 1.0, claps_needed: int = 2):
        self.min_peak = 0.25 / sensitivity      # absolute loudness a clap must reach
        self.ratio = 4.0 / sensitivity          # ...and how far above the background (RMS)
        self.min_high = 0.5                     # share of energy above 1.5 kHz
        self.claps_needed = claps_needed
        self.gap = (0.12, 0.9)                  # seconds allowed between claps
        self.noise = 0.01                       # running background level (RMS)
        self.recent = [0.0] * 3                 # RMS of the last ~100 ms
        self.t = 0.0
        self.pending = None                     # a sound that might turn out to be a clap
        self.claps: list[float] = []
        self.quiet_until = 0.0                  # ignore sound right after a trigger

    @classmethod
    def _energies(cls, block: np.ndarray) -> tuple[float, float]:
        spec = np.abs(np.fft.rfft(block * np.hanning(len(block)))) ** 2
        freqs = np.fft.rfftfreq(len(block), 1 / SAMPLE_RATE)
        return float(spec.sum()), float(spec[freqs >= cls.HIGH_HZ].sum())

    def feed(self, block: np.ndarray) -> bool:
        """Process one block. Returns True when the clap pattern is complete."""
        self.t += len(block) / SAMPLE_RATE
        peak = float(np.max(np.abs(block)))
        rms = float(np.sqrt(np.mean(block ** 2)))
        triggered = False

        if self.pending is not None:
            p = self.pending
            if self.t - p["start"] < 0.15:
                total, high = self._energies(block)
                p["total"] += total
                p["high"] += high
                p["peak"] = max(p["peak"], peak)
            else:
                short = rms < p["peak"] * 0.12
                hissy = p["high"] / max(p["total"], 1e-12) >= self.min_high
                if short and hissy:
                    self._register(p["start"])
                    triggered = self._complete()
                self.pending = None
        elif (self.t > self.quiet_until and peak > self.min_peak
              and rms > self.noise * self.ratio
              and max(self.recent) < rms * 0.25):
            total, high = self._energies(block)
            self.pending = {"start": self.t, "peak": peak, "total": total, "high": high}

        # Track background noise only from calm blocks, so claps don't raise it.
        if self.pending is None and peak < self.min_peak:
            self.noise = 0.95 * self.noise + 0.05 * max(rms, 1e-4)
        self.recent = self.recent[1:] + [rms]

        if self.claps and self.t - self.claps[-1] > self.gap[1]:
            self.claps.clear()                  # too slow: start counting again
        return triggered

    def _register(self, when: float) -> None:
        if self.claps and when - self.claps[-1] < self.gap[0]:
            return                              # echo of the same clap
        self.claps.append(when)

    def _complete(self) -> bool:
        if len(self.claps) >= self.claps_needed:
            self.claps.clear()
            self.quiet_until = self.t + 3.0     # don't re-trigger straight away
            return True
        return False


def server_is_up() -> bool:
    try:
        with urllib.request.urlopen(URL + "/api/info", timeout=1.5):
            return True
    except Exception:
        return False


def open_remo() -> None:
    if not server_is_up():
        print("Starting the Remo server...", flush=True)
        log = open(HERE / "server.log", "a")
        subprocess.Popen(
            [sys.executable, str(HERE / "server.py")],
            cwd=HERE, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        for _ in range(120):                    # loading Whisper can take a while
            if server_is_up():
                break
            time.sleep(0.5)
        else:
            print("The server didn't start; see server.log", flush=True)
            return
    print(f"Opening {URL}", flush=True)
    webbrowser.open(URL)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clap to open Remo")
    parser.add_argument("--claps", type=int, default=2, help="claps needed (default 2)")
    parser.add_argument("--sensitivity", type=float, default=1.0,
                        help="higher = reacts to softer claps (try 1.5), lower = fewer false alarms (try 0.7)")
    parser.add_argument("--calibrate", action="store_true", help="print sound levels instead of listening for claps")
    args = parser.parse_args()

    import sounddevice as sd

    detector = ClapDetector(args.sensitivity, args.claps)
    word = "twice" if args.claps == 2 else f"{args.claps} times" if args.claps > 1 else "once"
    print(f"Listening... clap {word} to open Remo. Press Ctrl+C to stop.", flush=True)
    if args.calibrate:
        print(f"A clap needs a peak above {detector.min_peak:.2f}. Clap and watch the numbers.", flush=True)

    silent_blocks = 0
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=BLOCK) as stream:
        while True:
            block, _ = stream.read(BLOCK)
            block = block[:, 0]
            peak = float(np.max(np.abs(block)))

            # All-zero audio for several seconds usually means no microphone permission.
            silent_blocks = silent_blocks + 1 if peak == 0.0 else 0
            if silent_blocks == int(5 * SAMPLE_RATE / BLOCK):
                print("The microphone is giving pure silence. Allow microphone access for this app in "
                      "System Settings > Privacy & Security > Microphone, then restart.", flush=True)

            if args.calibrate:
                if peak > 0.05:
                    bar = "#" * min(60, int(peak * 60))
                    print(f"peak {peak:.2f} {bar}", flush=True)
                continue

            if detector.feed(block):
                print("Clap clap! ", end="", flush=True)
                open_remo()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
