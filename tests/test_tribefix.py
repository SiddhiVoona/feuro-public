import pandas as pd

from feuro.tribefix import one_audio_per_file, words_once

TRANSCRIPT = pd.DataFrame({"text": ["a", "b", "c"], "start": [1.0, 50.0, 100.0], "duration": [0.5] * 3})


def buggy_run(events):
    """Mimics TRIBE's ExtractWordsFromAudio._run: full transcript per Audio row,
    shifted by start + offset."""
    parts = []
    for a in events.loc[events["type"] == "Audio"].itertuples():
        t = TRANSCRIPT.copy()
        t["type"] = "Word"
        t["start"] += a.start + a.offset
        parts.append(t)
    return pd.concat([events, *parts], ignore_index=True)


def chunks(file_start=10.0):
    # a 120 s file split like neuralset: start = file_start + s, offset = s
    return pd.DataFrame({
        "type": ["Audio"] * 3, "filepath": ["x.wav"] * 3,
        "start": [file_start + s for s in (0.0, 40.0, 80.0)],
        "offset": [0.0, 40.0, 80.0], "duration": [40.0] * 3,
    })


def test_bug_reproduced():
    words = buggy_run(chunks()).query("type == 'Word'")
    assert len(words) == 9 and words["start"].max() == 10.0 + 160 + 100


def test_words_once_at_true_times():
    ev = chunks()
    out = words_once(ev, buggy_run)
    words = out.query("type == 'Word'")
    assert words["text"].tolist() == ["a", "b", "c"]
    assert words["start"].tolist() == [11.0, 60.0, 110.0]
    audio = out.query("type == 'Audio'").reset_index(drop=True)[ev.columns]
    pd.testing.assert_frame_equal(audio, ev)  # chunks untouched


def test_one_audio_per_file_two_files():
    ev = pd.concat([chunks(0.0), chunks(500.0).assign(filepath="y.wav")], ignore_index=True)
    one = one_audio_per_file(ev)
    assert one["filepath"].tolist() == ["x.wav", "y.wav"] and one["start"].tolist() == [0.0, 500.0]


def test_existing_words_pass_through():
    ev = pd.concat([chunks(), pd.DataFrame({"type": ["Word"], "text": ["z"], "start": [0.0]})], ignore_index=True)
    assert words_once(ev, lambda e: e) is not None
