"""Fix for a TRIBE v2 word-timing bug on audio longer than 60 seconds.

TRIBE's text path (tribev2.demo_utils.get_audio_and_text_events) first cuts the
synthesized speech into Audio chunks of at most 60 s (ChunkEvents), then runs
ExtractWordsFromAudio. All chunks share one wav file, so the transcript of the WHOLE
file is attached to EVERY chunk, each copy shifted by chunk.start + chunk.offset.
neuralset sets chunk.start = file_start + s and chunk.offset = s for a chunk s
seconds into the file, so copy k lands at file_start + 2s + t. A 1,000-word text
(about 285 s of speech, 8 chunks) became 8,008 words spread over 1,331 s, and the
brain model saw the speech eight times, mostly at the wrong times. Any text whose
speech runs past 60 s is affected.

The fix keeps TRIBE's own transcription code and attaches each file's transcript
exactly once, at the file's true start on the timeline (chunk.start - chunk.offset).
Audio chunks themselves are untouched, so the audio features are unchanged.

Usage (before TribeModel.get_events_dataframe):  from feuro import tribefix; tribefix.patch()
Use a fresh cache folder: get_events results are cached by text, so a run that already
cached the duplicated events would return them again.

This file is my own wrapper. It contains none of Meta's code; it calls the tribev2
package, which you install separately under its own non-commercial license.
"""

from __future__ import annotations

import pandas as pd


def one_audio_per_file(audio: pd.DataFrame) -> pd.DataFrame:
    """One Audio row per wav file, placed at the file's start on the timeline."""
    one = audio.copy()
    offset = one["offset"].fillna(0.0) if "offset" in one else 0.0
    one["start"] = one["start"] - offset
    one["offset"] = 0.0
    return one.sort_values("start").drop_duplicates("filepath", keep="first")


def words_once(events: pd.DataFrame, original_run) -> pd.DataFrame:
    """events plus the transcribed Word events, each word once and at its true time."""
    if "Word" in set(events["type"]):
        return original_run(events)
    audio = events.loc[events["type"] == "Audio"]
    if audio.empty:
        return original_run(events)
    out = original_run(one_audio_per_file(audio))
    words = out.loc[out["type"] == "Word"]
    return pd.concat([events, words], ignore_index=True)


def patch() -> None:
    from tribev2.eventstransforms import ExtractWordsFromAudio

    if getattr(ExtractWordsFromAudio, "_feuro_words_once", False):
        return
    original = ExtractWordsFromAudio._run

    def _run(self, events):
        return words_once(events, lambda ev: original(self, ev))

    ExtractWordsFromAudio._run = _run
    ExtractWordsFromAudio._feuro_words_once = True
