"""Virtual microphone for v2 (AUDIO.md §6) — intentionally not implemented in v1.

v2 will create a ``module-null-sink`` with ``media.class=Audio/Source/Virtual`` (or a
filter-chain source) that a TTS writes the translated voice into; the call app then uses it
as its microphone. v1 must not create any virtual device so that calls are never affected.
"""
