import ast
import asyncio
import io
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest

from scuti_tts_ming3 import Ming3, download

UPSTREAM = Path(__file__).parents[1] / "src" / "scuti_tts_ming3" / "_upstream"


def test_vendored_imports_resolve_inside_the_package():
    """Every relative import points at a file that exists; no flat import of a sibling is left."""
    siblings = {path.stem for path in UPSTREAM.iterdir()}
    for path in UPSTREAM.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                assert not siblings & {alias.name.split(".")[0] for alias in node.names}, path
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.level == 0:
                assert node.module.split(".")[0] not in siblings, f"{path}: {node.module}"
                continue
            base = path.parents[node.level - 1]
            for part in (node.module or "").split("."):
                base = base / part
            if "talker_tn" in str(base):
                continue  # lazy, only for text_normalization=True, which the library never sets
            assert base.is_dir() or base.with_suffix(".py").is_file(), f"{path}: {node.module}"


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    calls = []

    class Wave:
        def __init__(self, level):
            self.data = np.full(100, level, dtype=np.float32)

        def detach(self):
            return self

        cpu = float = detach

        def numpy(self):
            return self.data

    class MingTTS:
        sample_rate = 1000

        def __init__(self, path, **kw):
            assert kw["text_normalization"] is False and kw["device"] == "cuda"

        def synthesize(self, **kw):
            if kw["text"] == "boom.":
                raise KeyError("engine")
            calls.append(kw)
            return Wave(0.0 if kw["text"] == "quiet." else 0.5)

    def snapshot_download(repo, *, local_dir, allow_patterns, **kw):
        for name in allow_patterns:
            (Path(local_dir) / name).write_bytes(b"x")

    nothing = lambda *a: None
    torch = types.SimpleNamespace(
        manual_seed=nothing,
        cuda=types.SimpleNamespace(is_available=lambda: True, empty_cache=nothing, manual_seed_all=nothing))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    monkeypatch.setitem(sys.modules, "scuti_tts_ming3._upstream.ming_tts", types.SimpleNamespace(MingTTS=MingTTS))
    return calls


def test_voices_modes_and_errors(fakes, tmp_path):
    async def go():
        with pytest.raises(FileNotFoundError):
            await Ming3.load(tmp_path)
        model = await Ming3.load(await download(tmp_path))
        out = await model.synthesize("One. Two.")
        with wave.open(io.BytesIO(out)) as wav:
            assert wav.getframerate() == 1000 and wav.getnframes() == 100 + 200 + 100  # two pieces and the pause
        assert fakes[0]["task"] == "IP" and fakes[0]["controls"] == {"ip": "US_Emma"}
        fakes.clear()
        await model.synthesize("One. Two.", voice_design="old and slow")
        assert len(fakes) == 1 and fakes[0]["task"] == "VOICE_DESIGN"
        for kwargs in ({"text": " "}, {"text": "a", "voice": "x"}, {"text": "a", "temperature": 2},
                       {"text": "a", "seed": -1}, {"text": "a", "voice_design": " "},
                       {"text": "a", "voice": "US_Emma", "instruction": "shout"}):
            with pytest.raises(ValueError):
                await model.synthesize(kwargs.pop("text"), **kwargs)
        for text in ("boom.", "quiet."):
            with pytest.raises(RuntimeError):
                await model.synthesize(text)
        await model.unload()
        with pytest.raises(RuntimeError):
            await model.synthesize("Hi.")

    asyncio.run(go())
