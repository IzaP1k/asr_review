import numpy as np
import pandas as pd

import config
from core.unit_markers import segment_markers
from core.voice_analysis import voice_analysis_config as voice_config

feature_names = list(voice_config.arousal_signs)


def segment_features(result):
    """Return the segment table with the 11 voice features (segments shorter than min_turn_sec get NaN)."""
    return result.add_features(segment_markers)


def robust_scores(values, speakers):
    """Return (value - speaker median) / (1.4826 * speaker MAD); NaN when the MAD is zero."""
    median = values.groupby(speakers).transform("median")
    spread = (values - median).abs().groupby(speakers).transform("median") * 1.4826
    return (values - median) / spread.replace(0, np.nan)


def outlier_table(features):
    """Return one row per segment and feature that differs from the typical value of its speaker."""
    rows = []
    for name in feature_names:
        scores = robust_scores(features[name], features["speaker"])
        typical = features.groupby("speaker")[name].transform("median")
        far = scores.abs() > config.outlier_k
        for index in features.index[far]:
            row = features.loc[index]
            values = {"value": round(row[name], 3), "typical": round(typical[index], 3), "score": round(scores[index], 2)}
            rows.append({"segment_id": row["segment_id"], "speaker": row["speaker"], "feature": name, **values})
    return pd.DataFrame(rows, columns=["segment_id", "speaker", "feature", "value", "typical", "score"])
