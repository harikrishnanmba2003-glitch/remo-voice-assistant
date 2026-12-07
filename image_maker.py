"""Creates pictures from a text description, locally on Apple Silicon.

Uses FLUX.2 Klein 4B through mflux (MLX). Ollama used to run image models too,
but removed that in 2026, so this runs inside the Remo server instead.

The model is loaded on the first picture (a few seconds), kept in memory while
pictures are being made, and freed after a while with no requests so it isn't
holding ~7 GB of memory all day.
"""

from __future__ import annotations

import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

# FLUX.2 Klein 4B, 6-bit: 6.6 GB, close to full quality. Smaller/faster: ...-mflux-q4 (4.6 GB).
REPO = os.getenv("IMAGE_MODEL", "mflux-community/flux2-klein-4b-mflux-q6")
BASE_MODEL = "flux2-klein-4b"
STEPS = int(os.getenv("IMAGE_STEPS", "4"))           # the model is distilled for 4 steps
UNLOAD_AFTER = float(os.getenv("IMAGE_UNLOAD_MINUTES", "10")) * 60


class ImageMaker:
    def __init__(self, repo: str = REPO):
        self.repo = repo
        self.name = repo.split("/")[-1]
        self._model = None
        # MLX ties its compute streams to the thread that loaded the model, so ALL model
        # work (load, draw, free) runs on this one long-lived thread. It also means one
        # picture at a time; later requests wait their turn.
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="image-maker")
        self._timer: threading.Timer | None = None

    def installed(self) -> bool:
        """True when the model is fully downloaded (no network needed)."""
        try:
            import mflux  # noqa: F401
            from huggingface_hub import snapshot_download

            snapshot_download(self.repo, local_files_only=True)
            return True
        except Exception:
            return False

    def _load(self):
        if self._model is None:
            from huggingface_hub import snapshot_download
            from mflux.models.common.config.model_config import ModelConfig
            from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein

            path = snapshot_download(self.repo, local_files_only=True)
            self._model = Flux2Klein(model_config=ModelConfig.from_name(BASE_MODEL), model_path=path)
        return self._model

    def _unload(self):
        if self._model is not None:
            import gc

            import mlx.core as mx

            self._model = None
            gc.collect()
            mx.clear_cache()

    def generate(self, prompt: str, width: int, height: int,
                 on_progress: Callable[[float, str], None] | None = None,
                 seed: int | None = None):
        """Returns (PIL image, seed). on_progress(fraction, label) is called along the way.
        Safe to call from any thread: the work itself runs on the image-maker thread."""
        return self._worker.submit(self._generate, prompt, width, height, on_progress, seed).result()

    def _generate(self, prompt, width, height, on_progress, seed):
        report = on_progress or (lambda *_: None)
        if self._timer:
            self._timer.cancel()
        if self._model is None:
            report(0.02, "Loading the picture model…")
        model = self._load()

        class Progress:
            def call_in_loop(self, t, seed, prompt, latents, config, time_steps, **_):
                report(0.1 + 0.8 * (t + 1) / config.num_inference_steps,
                       f"Step {t + 1} of {config.num_inference_steps}")

        progress = Progress()
        model.callbacks.register(progress)
        seed = seed if seed is not None else random.randint(0, 2**31 - 1)
        try:
            report(0.08, "Drawing…")
            started = time.time()
            result = model.generate_image(seed=seed, prompt=prompt, num_inference_steps=STEPS,
                                          width=width, height=height)
            report(1.0, f"Done in {time.time() - started:.0f} s")
        finally:
            model.callbacks.in_loop.remove(progress)
            self._timer = threading.Timer(UNLOAD_AFTER, lambda: self._worker.submit(self._unload))
            self._timer.daemon = True
            self._timer.start()
        return result.image, seed
