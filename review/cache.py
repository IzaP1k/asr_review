import hashlib

import pandas as pd

import config

# config values that change what the slow steps return; other thresholds are applied after the cache
cached_settings = (
    "frame_sec",
    "energy_margin_db",
    "noise_pct",
    "event_labels",
    "event_window_sec",
    "ast_model",
    "speaker_models",
    "osd_threshold",
    "osd_min_on",
    "embedding_min_sec",
    "min_turn_sec",
)


def settings_key():
    """Return a short hash of the settings of the slow steps."""
    values = repr([getattr(config, name) for name in cached_settings])
    return hashlib.sha1(values.encode()).hexdigest()[:8]


def cached(folder, name, compute):
    """Return the saved output of a slow step; compute and save it when there is none."""
    path = folder / "checks" / f"{name}_{settings_key()}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    value = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(value, path)
    return value
