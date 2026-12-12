"""scuti_tts_ming3: Ming-3.0-tts-0.5B dense GPU text-to-speech as a library.

``import scuti_tts_ming3`` stays fast: heavy packages are imported inside
functions. Public names: :data:`BUILDS`, :data:`DEFAULT_BUILD`,
:func:`download` (in :mod:`scuti_tts_ming3.download`) and :class:`Ming3`.

The model is the dense 0.5B checkpoint, pinned to one commit, and loading
never touches the network: call :func:`download` once to fetch the weights
into a folder, then :meth:`Ming3.load` from that folder and
:meth:`Ming3.synthesize` to speak text.

``download`` returns :data:`Path`; ``synthesize`` returns 16-bit mono WAV
bytes.
"""

from .download import download
from .engine import BUILDS, DEFAULT_BUILD, MODEL_ID, Ming3, REVISION, VOICES

__all__ = [
    "BUILDS",
    "DEFAULT_BUILD",
    "MODEL_ID",
    "Ming3",
    "REVISION",
    "VOICES",
    "download",
]
