import pytest

import config
from review.proposals import propose


@pytest.fixture(autouse=True)
def thresholds(monkeypatch):
    """Test the rules with fixed thresholds, whatever is set in the config."""
    monkeypatch.setattr(config, "repeat_min_overlap_sec", 0.5)
    monkeypatch.setattr(config, "repeat_short_sec", 0.5)
    monkeypatch.setattr(config, "repeat_short_share", 0.8)
    monkeypatch.setattr(config, "repeat_window_sec", 1.0)
    monkeypatch.setattr(config, "echo_start_sec", 0.1)
    monkeypatch.setattr(config, "echo_gap_sec", 0.5)


def segment(number, speaker, text, start=0.0, conf=0.9, sec=0.6):
    words = [{"w": w, "start": start + i * sec, "end": start + (i + 1) * sec, "conf": conf} for i, w in enumerate(text.split())]
    end = words[-1]["end"]
    return {"id": number, "speaker": speaker, "start": start, "end": end, "overlap_id": 0, "words": words}


def dropped(segments, flagged=()):
    """Return the ids of the segments with all words removed."""
    cards = propose(segments, set(flagged))
    return [part["id"] for card in cards for part in card["before"] if all(word["drop"] for word in part["words"])]


def test_single_word_loses_with_the_longer_sentence():
    assert dropped([segment(1, "a", "thing.", conf=1.0), segment(2, "b", "thing, basically.", conf=0.1)]) == [1]


def test_punctuation_and_hyphen_parts_are_not_words():
    assert dropped([segment(1, "a", "Mm -hmm."), segment(2, "b", "Mm -hmm, okay .")]) == [1]


def test_cut_off_word_is_a_repetition():
    assert dropped([segment(1, "a", "N"), segment(2, "b", "No way")]) == [1]


def test_speaker_flag_decides_between_equal_segments():
    pair = [segment(1, "a", "Same", conf=1.0), segment(2, "b", "Same", conf=0.5)]
    assert dropped(pair, flagged=[1]) == [1]
    assert dropped(pair) == [2]


def test_overlap_without_repetition_and_different_sentences_stay():
    assert dropped([segment(1, "a", "I think so."), segment(2, "b", "I think the first thing", start=0.5)]) == []
    assert dropped([segment(1, "a", "yes"), segment(2, "b", "no")]) == []


def test_segments_must_overlap_for_half_a_second():
    assert dropped([segment(1, "a", "okay"), segment(2, "b", "okay", start=1.5)]) == []
    assert dropped([segment(1, "a", "okay"), segment(2, "b", "okay", start=0.2)]) == []
    assert dropped([segment(1, "a", "okay"), segment(2, "b", "okay", start=0.1)]) == [2]


def test_short_segment_needs_most_of_it_covered():
    long = segment(2, "b", "thing basically", sec=0.33)
    assert dropped([segment(1, "a", "thing", sec=0.18), long]) == [1]
    assert dropped([segment(1, "a", "thing", start=-0.2, sec=0.18), long]) == []


def test_echo_chain_goes_to_one_speaker_and_other_words_stay():
    first = segment(1, "a", "so it will record", sec=0.2)
    second = segment(2, "b", "it will record okay um well", start=0.21, sec=0.2)
    [card] = propose([first, second], set())
    assert card["after"] == [{"speaker": "a", "text": "so"}, {"speaker": "b", "text": "it will record okay um well"}]


def test_one_chain_of_echoes_is_one_card():
    first = [segment(1, "a", "that", sec=0.2), segment(3, "a", "it", start=0.2, sec=0.2)]
    second = [segment(2, "b", "that", sec=0.2), segment(4, "b", "it works", start=0.2, sec=0.2)]
    assert len(propose(first + second, set())) == 1


def test_word_inside_a_stretched_word_is_a_repetition():
    long = segment(1, "a", "household machines,", sec=2.0)
    assert dropped([long, segment(2, "b", "machines,", start=3.4, sec=0.5)]) == [2]
