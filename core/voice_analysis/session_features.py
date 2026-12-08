import opensmile
import pandas as pd

from core import voice_utils as vu
from core.voice_analysis import arousal_utils
from core.voice_analysis import voice_analysis_config as config
from core.voice_analysis.session_segments import add_skip_reason, fragment_columns

pause_columns = ["silence_ratio", "n_pauses", "pause_mean", "pause_max"]
extra_columns = pause_columns + ["words_per_min"]
info_columns = ["fragment_id", "speaker", "start", "end", "time", "text", "overlap", "skip_reason"]


def make_smile():
    """Create the openSMILE extractor (eGeMAPS, 88 features per signal)."""
    return opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )


def fragment_row(smile, signal, sr, fragment):
    """Return openSMILE features, pause features and speech rate of one fragment."""
    part = vu.cut(signal, sr, fragment.start, fragment.end)
    row = smile.process_signal(part, sr).iloc[0].to_dict()
    row.update(vu.pause_features(part, sr)[pause_columns].to_dict())
    row["words_per_min"] = 60 * len(fragment.text.split()) / (fragment.end - fragment.start)
    return row


def fragment_features(signal, sr, fragments):
    """Add voice features to the fragments; skipped fragments keep empty values."""
    fragments = add_skip_reason(fragments)
    smile = make_smile()
    rows = []
    for fragment in fragments.itertuples():
        rows.append({} if fragment.skip_reason else fragment_row(smile, signal, sr, fragment))
    return pd.concat([fragments, pd.DataFrame(rows, index=fragments.index)], axis=1)


def smile_columns(features):
    """Return the names of the openSMILE columns of a feature table."""
    other = set(fragment_columns) | set(extra_columns) | {"skip_reason"}
    return [name for name in features.columns if name not in other]


def markers_table(features):
    """Return the arousal markers of the fragments under their short names."""
    wanted = {**config.arousal_columns, "words_per_min": "words_per_min", "silence_ratio": "silence_ratio"}
    source = features.reindex(columns=list(wanted.values()))
    return source.set_axis(list(wanted), axis=1)[list(config.arousal_signs)]


def add_arousal(features):
    """Return fragment info, arousal markers and the arousal index (empty for skipped fragments)."""
    markers = markers_table(features).assign(speaker=features["speaker"])
    index = arousal_utils.arousal_index(arousal_utils.speaker_zscores(markers))
    info = features.assign(time=(features["start"] + features["end"]) / 2)[info_columns]
    return pd.concat([info, markers.drop(columns="speaker"), index.rename("arousal")], axis=1)


def direction_table(arousal):
    """Return markers as z-scores per speaker, flipped so that plus always means more arousal."""
    zscores = arousal_utils.speaker_zscores(arousal)
    return arousal_utils.toward_arousal(zscores)


def speaker_baseline(arousal):
    """Return mean and standard deviation of every marker per speaker."""
    grouped = arousal.groupby("speaker")[list(config.arousal_signs)]
    return pd.concat([grouped.mean().add_suffix("_mean"), grouped.std().add_suffix("_std")], axis=1)
