import pandas as pd

from review import annotations
from review.server import byte_range


def test_clean_user():
    assert annotations.clean_user(" Iza P. ") == "iza_p"
    assert annotations.clean_user("../../etc") == "etc"


def test_state_round_trip(tmp_path):
    assert annotations.load_state("iza", "ami_60_5", tmp_path) == annotations.empty_state()
    state = {"ratings": {"0": {"label": "ok", "note": ""}}, "verdicts": {}, "manual": []}
    annotations.save_state("Iza", "ami_60_5", state, tmp_path)
    loaded = annotations.load_state("iza", "ami_60_5", tmp_path)
    assert loaded["ratings"] == state["ratings"]
    assert loaded["user"] == "iza"


def test_collect_and_precision(tmp_path):
    first = {
        "ratings": {"1": {"label": "text", "note": "x"}},
        "verdicts": {"tempo|0.00|1.00|fast: 20": {"verdict": "confirmed"}, "loud|2.00|3.00|loud": {"verdict": "rejected"}},
        "manual": [{"id": 1, "segment_id": None, "kind": "missed_speech", "start": 4.0, "end": 5.0, "text": "", "note": ""}],
    }
    second = {"verdicts": {"tempo|0.00|1.00|fast: 20": {"verdict": "rejected"}}}
    annotations.save_state("iza", "clip", first, tmp_path)
    annotations.save_state("ola", "clip", second, tmp_path)
    ratings, verdicts, manual = annotations.collect(tmp_path)
    assert len(ratings) == 1
    assert manual["kind"].tolist() == ["missed_speech"]
    precision = annotations.flag_precision(verdicts).set_index("kind")
    assert precision.loc["tempo", "precision"] == 0.5
    assert precision.loc["loud", "precision"] == 0.0
    agreement = annotations.user_agreement(verdicts)
    assert agreement["people"].tolist() == [2]


def test_flag_precision_empty():
    assert annotations.flag_precision(pd.DataFrame()).empty


def test_byte_range():
    assert byte_range("bytes=0-", 100) == (0, 99)
    assert byte_range("bytes=10-19", 100) == (10, 19)
    assert byte_range(None, 100) is None
