import pandas as pd

from review import disagreement, flags, outliers, runs


def test_text_wer():
    assert disagreement.text_wer("Ala ma kota.", "ala ma kota") == 0.0
    assert disagreement.text_wer("", "") == 0.0
    assert disagreement.text_wer("", "coś") == 1.0
    assert disagreement.text_wer("ala ma kota", "ala ma psa") == 1 / 3


def test_segment_disagreement_flags_largest_pair():
    texts = pd.DataFrame({"segment_id": [0], "a": ["ala ma kota"], "b": ["ala ma kota"], "c": ["zupełnie inne"]})
    table = disagreement.segment_disagreement(texts)
    assert table["wer__a__b"].item() == 0.0
    assert table["flag"].item() == "disagreement"


def test_segment_words_use_middle_and_speaker():
    words = pd.DataFrame(
        {"start": [0.0, 0.9, 0.5], "end": [0.4, 1.5, 0.8], "text": ["a", "b", "c"], "speaker": ["s1", "s1", "s2"]}
    )
    seg = {"start": 0.0, "end": 1.0, "speaker": "s1"}
    assert runs.segment_words(seg, words)["text"].tolist() == ["a"]


def test_robust_scores_find_outlier():
    values = pd.Series([1.0, 1.1, 0.9, 1.0, 5.0])
    scores = outliers.robust_scores(values, pd.Series(["a"] * 5))
    assert abs(scores.iloc[-1]) > 3
    assert abs(scores.iloc[0]) < 1


def test_loose_flags_outside_segments():
    segments = [{"segment_id": 0, "start": 0.0, "end": 1.0}]
    inside = {"segment_id": None, "start": 0.5, "end": 0.6, "kind": "loud", "detail": ""}
    outside = {"segment_id": None, "start": 2.0, "end": 2.5, "kind": "loud", "detail": ""}
    found = flags.loose_flags([inside, outside], segments)
    assert [flag["start"] for flag in found] == [2.0]
    assert found[0]["key"] == "loud|2.00|2.50|"
