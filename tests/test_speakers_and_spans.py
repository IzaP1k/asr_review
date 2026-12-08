import numpy as np
import pandas as pd

from review import spans
from review import speaker_checks as speakers


def segments_of(rows):
    return pd.DataFrame(rows, columns=["segment_id", "speaker", "start", "end", "text"])


def test_speaker_blocks_join_uninterrupted_segments():
    segments = segments_of(
        [
            [0, "s1", 0.0, 1.0, "Ala ma"],
            [1, "s1", 2.5, 3.0, "kota."],
            [2, "s2", 3.2, 4.0, "Tak."],
            [3, "s1", 4.5, 5.0, "No."],
        ]
    )
    blocks = speakers.speaker_blocks(segments)
    assert blocks["n_segments"].tolist() == [2, 1, 1]
    assert blocks["gaps"].iloc[0] == [1.5]
    summary = speakers.block_summary(blocks)
    assert summary["split_blocks"] == 1
    assert summary["gap_median_sec"] == 1.5


def test_mid_sentence_changes():
    segments = segments_of([[0, "s1", 0.0, 1.0, "Ala ma"], [1, "s2", 1.0, 2.0, "Tak."], [2, "s1", 2.0, 3.0, "No"]])
    found = speakers.mid_sentence_changes(segments)
    assert found["segment_id"].tolist() == [0]


def test_pair_overlaps_only_between_speakers():
    turns = pd.DataFrame({"start": [0.0, 1.0, 1.5], "end": [2.0, 3.0, 1.8], "speaker": ["a", "b", "a"]})
    found = spans.pair_overlaps(turns)
    assert list(zip(found["start"], found["end"])) == [(1.0, 2.0), (1.5, 1.8)]


def test_mask_round_trip():
    times = spans.frame_times(2.0, 0.5)
    mask = spans.spans_mask([(0.5, 1.5)], times, 0.5)
    assert mask.tolist() == [False, True, True, False]
    back = spans.mask_spans(mask, times, 0.5)
    assert list(zip(back["start"], back["end"])) == [(0.5, 1.5)]


def test_speaker_consistency_flags_far_segment():
    segments = segments_of([[0, "s1", 0, 2, ""], [1, "s1", 2, 4, ""], [2, "s1", 4, 6, ""]])
    embeddings = {0: np.array([1.0, 0.0]), 1: np.array([1.0, 0.1]), 2: np.array([-1.0, 0.0])}
    table = speakers.speaker_consistency(segments, embeddings)
    assert table.loc[table["segment_id"] == 2, "flag"].item() == "speaker_mismatch"
    assert table.loc[table["segment_id"] == 0, "flag"].item() == ""


def test_split_parts_keeps_the_shorter_rest():
    from review.clips import split_parts

    assert split_parts(1500, 600) == [(0, 600), (600, 600), (1200, 300)]
    assert split_parts(1200, 600) == [(0, 600), (600, 600)]
