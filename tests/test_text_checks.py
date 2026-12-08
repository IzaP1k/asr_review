import pandas as pd

from review import text_checks as text


def test_clean_tokens_drops_punctuation():
    assert text.clean_tokens("Tak, tak... Dzień-dobry!") == ["tak", "tak", "dzień-dobry"]


def test_repeated_runs_finds_unigram_and_bigram():
    assert text.repeated_runs(["tak"] * 4, 1) == [{"ngram": "tak", "count": 4}]
    tokens = ["no", "i", "no", "i", "no", "i", "koniec"]
    assert text.repeated_runs(tokens, 2) == [{"ngram": "no i", "count": 3}]
    assert text.repeated_runs(["a", "b", "a"], 1) == []


def test_compression_ratio_is_high_for_loops():
    loop = "dziękuję bardzo " * 30
    plain = "Dzisiaj rozmawiamy o tym, jak minął tydzień i co było trudne."
    assert text.compression_ratio(loop) > 2.4
    assert text.compression_ratio(plain) < 2.4
    assert text.compression_ratio("") == 0.0


def test_heuristic_reasons():
    assert "no_vowel" in text.heuristic_reasons("xkzqw")
    assert "consonants" in text.heuristic_reasons("abcdfghk")
    assert "same_letter" in text.heuristic_reasons("aaaa")
    assert "digits_letters" in text.heuristic_reasons("a1b")
    assert text.heuristic_reasons("dzień") == []
    assert text.heuristic_reasons("z") == []


def test_trigram_model_scores_junk_lower():
    model = text.TrigramModel(["dom", "domek", "kot", "kotek", "las", "lasek"] * 5)
    assert model.word_logprob("domek") > model.word_logprob("xqzv")


def test_is_unknown():
    assert text.is_unknown("xkzqwj")
    assert not text.is_unknown("dzień")
    assert not text.is_unknown("meeting")


def test_rate_flags_by_speaker():
    rates = pd.DataFrame(
        {"speaker": ["a"] * 21, "chars_per_sec": list(range(1, 21)) + [100.0], "segment_id": range(21)}
    )
    flags = text.rate_flags(rates)
    assert flags["flag"].iloc[-1] == "fast"
    assert flags["flag"].iloc[0] == "slow"
    few = text.rate_flags(rates.head(4))
    assert (few["flag"] == "").all()


def test_word_time_flags():
    words = pd.DataFrame({"start": [0.0, 1.0, 2.0], "end": [0.0, 1.3, 5.0], "word": ["a", "b", "c"]})
    flags = text.word_time_flags(words)
    assert flags["flag"].tolist() == ["zero_length", "long_word"]
