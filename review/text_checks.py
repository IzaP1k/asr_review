import math
import re
import zlib
from collections import Counter

import numpy as np
import pandas as pd
from wordfreq import top_n_list, zipf_frequency

import config


def clean_tokens(text):
    """Return the lower-case words of a text without punctuation."""
    return re.findall(r"[^\W_]+(?:['-][^\W_]+)*", text.lower())


def segment_rates(segments):
    """Return words and characters per second of every segment."""
    sec = (segments["end"] - segments["start"]).clip(lower=1e-3)
    words = segments["text"].map(lambda text: len(clean_tokens(text)))
    chars = segments["text"].str.replace(r"\s", "", regex=True).str.len()
    return segments[["segment_id", "speaker", "start", "end"]].assign(
        words_per_sec=(words / sec).round(2), chars_per_sec=(chars / sec).round(2)
    )


def rate_flags(rates):
    """Mark segments slower or faster than the percentiles of their own speaker."""
    by_speaker = rates.groupby("speaker")["chars_per_sec"]
    low = by_speaker.transform(lambda values: np.percentile(values, config.rate_low_pct))
    high = by_speaker.transform(lambda values: np.percentile(values, config.rate_high_pct))
    enough = by_speaker.transform("count") >= config.rate_min_segments
    slow = enough & (rates["chars_per_sec"] < low)
    fast = enough & (rates["chars_per_sec"] > high)
    return rates.assign(flag=np.select([slow, fast], ["slow", "fast"], ""))


def word_time_flags(words):
    """Return the words of zero length or longer than word_max_sec."""
    sec = words["end"] - words["start"]
    flag = np.select([sec < config.word_min_sec, sec > config.word_max_sec], ["zero_length", "long_word"], "")
    flagged = words.assign(sec=sec.round(3), flag=flag)
    return flagged[flagged["flag"] != ""]


def repeated_runs(tokens, size):
    """Return the n-grams of the given size repeated at least min_repeats times in a row, with the count."""
    runs = []
    index = 0
    while index + size <= len(tokens):
        gram = tokens[index : index + size]
        count = 1
        while tokens[index + count * size : index + (count + 1) * size] == gram:
            count += 1
        if count >= config.min_repeats:
            runs.append({"ngram": " ".join(gram), "count": count})
            index += count * size
        else:
            index += 1
    return runs


def compression_ratio(text):
    """Return the length of the text divided by the length of its zlib compressed form (as in Whisper)."""
    data = text.encode()
    if not data:
        return 0.0
    return len(data) / len(zlib.compress(data))


def repetition_table(segments):
    """Return per segment the repeated n-grams and the compression ratio, with a flag."""
    rows = []
    for seg in segments.itertuples():
        tokens = clean_tokens(seg.text)
        runs = [run for size in config.ngram_sizes for run in repeated_runs(tokens, size)]
        ratio = compression_ratio(seg.text)
        too_high = ratio > config.compression_max
        flag = "repetition" if runs or too_high else ""
        repeats = "; ".join(f"{run['ngram']} x{run['count']}" for run in runs)
        rows.append({"segment_id": seg.segment_id, "repeats": repeats, "compression": round(ratio, 2), "flag": flag})
    return pd.DataFrame(rows, columns=["segment_id", "repeats", "compression", "flag"])


def heuristic_reasons(word):
    """Return the reasons why a word looks like junk: no vowel, many consonants, one letter repeated, digits."""
    reasons = []
    letters = re.sub(r"[^a-ząćęłńóśźż]", "", word)
    has_vowel = any(letter in config.vowels for letter in letters)
    long_enough = len(letters) >= config.no_vowel_min_letters
    if long_enough and not has_vowel:
        reasons.append("no_vowel")
    consonants = f"[^{config.vowels}\\W\\d_]{{{config.max_consonants + 1},}}"
    if re.search(consonants, word):
        reasons.append("consonants")
    if re.search(rf"(.)\1{{{config.max_same_letter - 1},}}", word):
        reasons.append("same_letter")
    has_digit = any(char.isdigit() for char in word)
    if has_digit and letters:
        reasons.append("digits_letters")
    return reasons


def is_unknown(word):
    """Tell if wordfreq knows the word in none of the languages."""
    scores = [zipf_frequency(word, language) for language in config.wordfreq_languages]
    return max(scores) <= config.zipf_min


class TrigramModel:
    """Character trigram model trained on the most frequent Polish and English words."""

    def __init__(self, words=None):
        words = words or training_words()
        self.counts = Counter()
        self.contexts = Counter()
        for word in words:
            for gram in word_grams(word):
                self.counts[gram] += 1
                self.contexts[gram[:2]] += 1
        self.alphabet = len({char for gram in self.counts for char in gram})

    def gram_logprob(self, gram):
        """Return the log probability of the last letter of a trigram (add-one smoothing)."""
        count = self.counts[gram] + 1
        total = self.contexts[gram[:2]] + self.alphabet
        return math.log(count / total)

    def word_logprob(self, word):
        """Return the mean log probability of the trigrams of a word."""
        grams = word_grams(word)
        return sum(self.gram_logprob(gram) for gram in grams) / len(grams)


def word_grams(word):
    """Return the character trigrams of a word with start and end marks."""
    padded = f"^^{word}$"
    return [padded[index : index + 3] for index in range(len(padded) - 2)]


def training_words():
    """Return the most frequent words of every language for the trigram model."""
    words = []
    for language in config.wordfreq_languages:
        words.extend(top_n_list(language, config.trigram_vocab_size))
    return [word for word in words if word.isalpha()]


def junk_table(words, model):
    """Return every word with the verdict of the three junk methods: wordfreq, trigram model, heuristics."""
    rows = []
    for word in words.itertuples():
        for token in clean_tokens(word.text):
            logprob = model.word_logprob(token)
            reasons = heuristic_reasons(token)
            rows.append(
                {
                    "start": word.start,
                    "end": word.end,
                    "speaker": word.speaker,
                    "word": token,
                    "wordfreq": is_unknown(token),
                    "trigram_logprob": round(logprob, 2),
                    "trigram": token.isalpha() and logprob < config.trigram_min_logprob,
                    "heuristic": bool(reasons),
                    "reasons": ", ".join(reasons),
                }
            )
    return pd.DataFrame(rows)


def junk_agreement(junk):
    """Return how many words every junk method flags and how many of them the other methods flag too."""
    methods = ["wordfreq", "trigram", "heuristic"]
    rows = []
    for method in methods:
        flagged = junk[junk[method]]
        row = {"method": method, "flagged": len(flagged)}
        for other in methods:
            row[f"also_{other}"] = int(flagged[other].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def segment_confidence(words, segments):
    """Return the mean and lowest Whisper word probability of every segment and the number of uncertain words."""
    rows = []
    for seg in segments.itertuples():
        inside = words[words["segment_id"] == seg.segment_id]["conf"].dropna()
        low = int((inside < config.conf_low).sum())
        mean = inside.mean() if len(inside) else np.nan
        flag = "low_conf" if mean < config.segment_conf_low else ""
        row = {"segment_id": seg.segment_id, "conf_mean": round(mean, 3), "conf_min": inside.min()}
        rows.append({**row, "low_words": low, "flag": flag})
    return pd.DataFrame(rows)
