# scuti_tts_ming3

[Ming-3.0-tts-0.5B](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B) text to speech on an NVIDIA GPU, in your own process. The old service measured about 3.7 GB of GPU memory.

Run against the real model on 2026-12-12 (Windows 11, RTX 4050 Laptop): the default voice, a built-in speaker and a voice design worked, with a peak of about 3 GB of GPU memory. Cloning was not tried. The unit tests use stand-ins.

## Install

```bash
uv add "scuti-tts-ming3 @ git+https://github.com/ScutiModelLibraries/scuti_tts_ming3.git"
```

Add this to **your** project's `pyproject.toml`, or you get a CPU-only `torch` (index settings do not carry over from a library):

```toml
[tool.uv.sources]
torch = { index = "pytorch-cu124" }
torchaudio = { index = "pytorch-cu124" }

[[tool.uv.index]]
name = "pytorch-cu124"
url = "https://download.pytorch.org/whl/cu124"
explicit = true
```

It needs Python 3.12 and pins `torch` 2.6.0 and `transformers` 4.46.3, so it cannot share an environment with `scuti_tts_audio8`, `scuti_tts_kitten2`, `scuti_img_tem` or `scuti_cnv_bitnet2b`.

## Example

```python
import asyncio
from pathlib import Path

from scuti_tts_ming3 import Ming3, download


async def main() -> None:
    folder = await download("weights/ming3")  # about 3 GB, once
    model = await Ming3.load(folder)
    wav = await model.synthesize("Hello there. [Laughter] Nice to see you.", voice="UK_George")
    await asyncio.to_thread(Path("hello.wav").write_bytes, wav)
    await model.unload()


asyncio.run(main())
```

## Details

- `synthesize` returns a 16-bit mono WAV. Text is 1 to 5000 characters, spoken one sentence at a time.
- Choose at most one of: `voice` (`US_Emma` by default, `UK_George`, `UK_Charlotte`, `灵小柔`, `灵楷`), `voice_design` (a description of a voice) or `instruction` (how to say it).
- `temperature` is 0 to 1.5 (default 0). Without a `seed`, each call draws a random one.
- Inline tags such as `[Uhm]`, `[Sigh]` and `[Laughter]` are passed to the model; capital letters matter.
- No voice cloning: the old service turned it off because cloned speech lost the first word. No text normalization, so write numbers as you want them spoken.
- Errors: `ValueError` bad input, `FileNotFoundError` missing weights, `RuntimeError` no GPU, a failed or silent result, or an unloaded model.

The model code in `_upstream/` is from inclusionAI under the MIT license (see the `LICENSE` there).
