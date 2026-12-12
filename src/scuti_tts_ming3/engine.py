"""Ming-3.0-tts-0.5B dense text-to-speech, loaded in this process on a GPU.

``import scuti_tts_ming3`` stays fast: heavy packages are imported inside
functions. Public names: :data:`BUILDS`, :data:`DEFAULT_BUILD`,
:func:`download` (in :mod:`scuti_tts_ming3.download`) and :class:`Ming3`.

The model and its runtime are bundled in :mod:`scuti_tts_ming3._upstream` and
the weights are pinned to one commit, so loading never touches the network:
call :func:`download` once to fetch the weights into a folder, then
:meth:`Ming3.load` from that folder.

Text is spoken one sentence at a time with a fixed 0.2 s pause between the
pieces; a designed or freeform voice is one call. One generation runs at a
time per instance.
"""

from __future__ import annotations

import asyncio
import os
import random
import re
from pathlib import Path
from typing import Any

MODEL_ID = "inclusionAI/Ming-3.0-tts-0.5B"
REVISION = "ffd36ab5764c39c7e5565dfed66a3aeeced58ab9"
BUILDS = ("dense",)
DEFAULT_BUILD = "dense"  # the only build: the dense 0.5B checkpoint

VOICES = ("US_Emma", "UK_George", "UK_Charlotte", "灵小柔", "灵楷")
DEFAULT_VOICE = "US_Emma"

# Files a complete checkpoint must carry for download() to fetch and for
# load() to refuse to start without them.
FILES = (
    "config.json",
    "configuration.json",
    "model.safetensors",
    "campplus.onnx",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "merges.txt",
    "vocab.json",
)
REQUIRED = ("config.json", "model.safetensors", "campplus.onnx", "tokenizer.json")

MAX_TEXT_CHARS = 5000
MAX_DESIGN_CHARS = 2000
MAX_TEMPERATURE = 1.5
MAX_SEED = 2**62
MAX_DECODE_STEPS = 1000
SILENT_PEAK = 100  # of 32767 (about -50 dB); a failed run sits near zero, speech peaks far above this
PAUSE_SECONDS = 0.2  # added between sentences, on top of the short tail upstream keeps on each one
BOUNDARY = re.compile(r"(?<=[.!?;:])\s+|(?<=[。！？；：])\s*")  # not inside "3.14" or "10:30"


def sentences(text: str) -> list[str]:
    """One piece per sentence; a piece with nothing to say ("...") is dropped."""
    return [part for part in map(str.strip, BOUNDARY.split(text.strip())) if any(char.isalnum() for char in part)]


def task_arguments(voice: str | None, voice_design: str | None, instruction: str | None) -> dict[str, Any]:
    """Map the disjoint options to the upstream task modes without any reference audio.

    ``voice_design`` and ``instruction`` stay in one call; a plain voice or the
    default go through the built-in voice (IP) mode.
    """
    args: dict[str, Any] = {"use_zero_spk_emb": True}
    if voice_design:
        args.update(task="VOICE_DESIGN", controls={"style": voice_design})
    elif instruction:
        args.update(task="FREEFORM", instruction=instruction)
    else:
        args.update(task="IP", controls={"ip": voice or DEFAULT_VOICE})
    return args


def _audible(pcm: bytes) -> bool:
    """False when 16-bit little-endian `pcm` is empty or never rises above SILENT_PEAK."""
    return len(pcm) >= 2 and max(map(abs, memoryview(pcm[: len(pcm) // 2 * 2]).cast("h"))) > SILENT_PEAK


class Ming3:
    """A loaded model that turns text into 16-bit mono WAV speech on the GPU.

    Calls on one instance run one at a time (an :class:`asyncio.Lock` guards
    inference). Use :meth:`unload` to drop the model and free GPU memory.
    """

    def __init__(self, model: Any, rate: int, build: str) -> None:
        self._model = model
        self._rate = rate
        self._build = build
        self._lock = asyncio.Lock()
        self._closed = False

    @property
    def voices(self) -> tuple[str, ...]:
        """The voices this instance serves: the five built-in voices."""
        return VOICES

    @classmethod
    async def load(
        cls,
        folder: str | os.PathLike[str],
        build: str = DEFAULT_BUILD,
    ) -> "Ming3":
        """Load the downloaded weights in `folder` (GPU only, no network).

        Raises :class:`ValueError` when `build` is not one of :data:`BUILDS`,
        :class:`FileNotFoundError` when any weight file is missing from
        `folder`, and :class:`RuntimeError` without an NVIDIA GPU or when the
        model fails to build.
        """
        if build not in BUILDS:
            raise ValueError(f"build must be one of {', '.join(BUILDS)}, not {build!r}")
        folder = Path(folder)
        missing = [name for name in REQUIRED if not (folder / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"model weights missing under {folder}: {', '.join(missing)} not found"
            )

        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Ming3 needs an NVIDIA GPU")

        # The runtime is bundled and the files come from the read-only folder,
        # so nothing here reaches the network.
        def build_model() -> tuple[Any, int]:
            from ._upstream.ming_tts import MingTTS

            model = MingTTS(
                str(folder), device="cuda", text_normalization=False, cache_prompts=False
            )
            return model, int(model.sample_rate)

        try:
            model, rate = await asyncio.to_thread(build_model)
        except Exception as exc:
            raise RuntimeError("Ming3 failed to load") from exc

        return cls(model, rate, build)

    @property
    def closed(self) -> bool:
        return self._closed

    async def unload(self) -> None:
        """Drop the model and free GPU memory. Calls after this raise :class:`RuntimeError`."""
        if self._closed:
            return
        async with self._lock:  # wait for a running generation
            self._closed = True
            self._model = None
        import torch

        torch.cuda.empty_cache()

    async def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        seed: int | None = None,
        temperature: float = 0.0,
        voice_design: str | None = None,
        instruction: str | None = None,
    ) -> bytes:
        """Speak `text` as 16-bit mono WAV bytes at the model sample rate.

        `voice` must be ``None`` or one of :data:`VOICES`. `seed` pins the
        random stream; without one a random 62-bit seed is drawn, as the old
        service did. `voice_design` (a style description) and `instruction`
        (freeform delivery) each come at most once, in place of `voice`, and
        each is 1 to 2000 characters. `text` is 1 to 5000 characters. Inline
        tags such as ``[Laughter]`` pass through unchanged.
        """
        self._validate(text, voice, seed, temperature, voice_design, instruction)

        # A designed or freeform voice is described per call, so it stays one
        # call; everything else goes sentence by sentence.
        one_call = voice_design or instruction
        pieces = [text] if one_call else (sentences(text) or [text])
        arguments = task_arguments(voice, voice_design, instruction)
        resolved_seed = seed if seed is not None else random.getrandbits(62)
        gap = b"\0\0" * int(PAUSE_SECONDS * self._rate)

        async with self._lock:
            if self._closed:
                raise RuntimeError("Ming3 is unloaded")
            try:
                parts = [
                    await asyncio.to_thread(self._speak, piece, resolved_seed, temperature, arguments)
                    for piece in pieces
                ]
            except ValueError:
                # Upstream rejects its own bad input (unknown control, empty
                # instruction); keep the type so callers can catch it.
                raise
            except Exception as exc:
                raise RuntimeError("Ming3 could not synthesize speech from that input") from exc
            pcm = gap.join(parts)

        if not _audible(pcm):
            raise RuntimeError("The model produced no audible speech.")
        return self._wav_bytes(pcm)

    def _validate(
        self,
        text: Any,
        voice: Any,
        seed: Any,
        temperature: Any,
        voice_design: Any,
        instruction: Any,
    ) -> None:
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT_CHARS:
            raise ValueError("text must be a non-blank string with 1 to 5000 characters")
        if voice is not None and voice not in VOICES:
            raise ValueError(f"voice must be None or one of {', '.join(VOICES)}, not {voice!r}")
        if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
                or not 0 <= temperature <= MAX_TEMPERATURE):
            raise ValueError(f"temperature must be a number from 0 to {MAX_TEMPERATURE}")
        if (seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)
                or not 0 <= seed <= MAX_SEED)):
            raise ValueError(f"seed must be an integer from 0 to {MAX_SEED}")
        for name, value in (("voice_design", voice_design), ("instruction", instruction)):
            if value is not None and (not isinstance(value, str) or not value.strip() or len(value) > MAX_DESIGN_CHARS):
                raise ValueError(
                    f"{name} must be a non-blank string with 1 to {MAX_DESIGN_CHARS} characters"
                )
        if sum(part is not None for part in (voice, voice_design, instruction)) > 1:
            raise ValueError("at most one of voice, voice_design and instruction may be set")

    def _speak(self, piece: str, seed: int, temperature: float, arguments: dict[str, Any]) -> bytes:
        """One piece of text as 16-bit little-endian mono PCM at the model rate.

        Seeds every generator from `seed`, exactly as the old service's
        ``Speaker.speak`` did.
        """
        import numpy as np
        import torch

        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        wave = self._model.synthesize(
            text=piece, temperature=temperature, max_decode_steps=MAX_DECODE_STEPS, **arguments
        )
        return (np.clip(wave.detach().cpu().float().numpy().reshape(-1), -1, 1) * 32767).astype("<i2").tobytes()

    def _wav_bytes(self, pcm: bytes) -> bytes:
        import io
        import wave

        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setparams((1, 2, self._rate, 0, "NONE", "not compressed"))
            wav.writeframes(pcm)
        return buffer.getvalue()
