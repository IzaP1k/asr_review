from itertools import combinations

import jiwer
import pandas as pd

import config
from review.text_checks import clean_tokens


def normalize(text):
    """Return the text in lower case without punctuation."""
    return " ".join(clean_tokens(text))


def text_wer(reference, hypothesis):
    """Return the word error rate between two texts (0 when both are empty, 1 when only one is)."""
    reference = normalize(reference)
    hypothesis = normalize(hypothesis)
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return jiwer.wer(reference, hypothesis)


def pair_name(first, second):
    """Return the column name of a model pair."""
    return f"wer__{first}__{second}"


def segment_disagreement(texts):
    """Return the word error rate between every pair of models for every segment, with the largest one."""
    models = [column for column in texts.columns if column != "segment_id"]
    table = texts[["segment_id"]].copy()
    for first, second in combinations(models, 2):
        values = [text_wer(a, b) for a, b in zip(texts[first], texts[second])]
        table[pair_name(first, second)] = [round(value, 3) for value in values]
    pair_columns = [column for column in table.columns if column.startswith("wer__")]
    largest = table[pair_columns].max(axis=1)
    flag = largest.gt(config.wer_high).map({True: "disagreement", False: ""})
    return table.assign(wer_max=largest, flag=flag)


def mean_disagreement(table):
    """Return the mean word error rate of every model pair."""
    pair_columns = [column for column in table.columns if column.startswith("wer__")]
    means = table[pair_columns].mean().round(3)
    return pd.DataFrame({"pair": [name.removeprefix("wer__") for name in pair_columns], "mean_wer": means.values})
