# scuti_tts_ming3

Ming-3.0-tts-0.5B dense GPU text-to-speech, as a library. It loads the pinned
`inclusionAI/Ming-3.0-tts-0.5B` weights from a folder and speaks text on an
NVIDIA GPU. No web server, admin page, tokens, settings files or Docker.
Other projects install it and call it.

## Layout

- `pyproject.toml` — hatchling, `requires-python = ">=3.12,<3.13"`, version `0.1.0`,
  src layout; dependencies match the old service's inference stack
  (`torch==2.6.0` and `torchaudio==2.6.0` from the CUDA 12.4 index)
- `src/scuti_tts_ming3/__init__.py` — exports the public names (`__all__`); code lives in
  `engine.py` and `download.py` beside it
- `src/scuti_tts_ming3/_upstream/` — the upstream Ant Group runtime (its LICENSE is kept),
  with flat imports turned relative. The pynini text normalizer (`frontend/talker_tn`)
  is not bundled: the library runs with `text_normalization=False` and offers no
  normalize option
- `CHANGELOG.md` with the `0.1.0` entry; `README.md`, `LICENSE` and `.gitignore` stay
  as they are; the old service is at git tag `service-final`

## Rules

- Public calls that load, infer or download are `async`; blocking work runs with
  `asyncio.to_thread`
- An instance holding a model guards inference with one `asyncio.Lock`; `unload()`
  waits for it, drops the model and frees the GPU cache; calls after it raise
  `RuntimeError`
- Heavy model packages are imported inside functions, so importing the package
  stays fast
- Errors are standard: `ValueError` bad input, `FileNotFoundError` missing weights,
  `RuntimeError` engine failure; an upstream `ValueError` keeps its type; other
  causes are chained
- No voice cloning, saved voices, streaming or prompt cache; at most one of
  `voice` / `voice_design` / `instruction` per call
- No shared base package and no imports from LocalRouter
