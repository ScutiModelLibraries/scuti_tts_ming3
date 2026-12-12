# Changelog

## 0.1.0

The `TTS_Ming3_Model` service became a library. It now loads the
`inclusionAI/Ming-3.0-tts-0.5B` dense weights from a folder and speaks text
on an NVIDIA GPU, with no web server, tokens, settings or Docker. The old
service is preserved at git tag `service-final`.

Public interface: `BUILDS` (`"dense"`), `DEFAULT_BUILD` (`"dense"`),
`VOICES`, `download(folder, build)` and the `Ming3` class (`load`, `voices`,
`synthesize`, `unload`). Voice cloning stays off; at most one of `voice`,
`voice_design` and `instruction` is accepted per call.
