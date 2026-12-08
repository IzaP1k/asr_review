import pandas as pd
import torch

from core import config

region_columns = ["start", "end"]


def silero_regions(signal, rate):
    """Return the speech regions found by Silero VAD as a table with start and end in seconds."""
    from silero_vad import get_speech_timestamps, load_silero_vad

    model = load_silero_vad()
    min_ms = int(config.vad_min_sec * 1000)
    stamps = get_speech_timestamps(
        torch.from_numpy(signal),
        model,
        sampling_rate=rate,
        return_seconds=True,
        min_speech_duration_ms=min_ms,
    )
    return pd.DataFrame(stamps, columns=region_columns)


def turn_regions(turns):
    """Return the speaker turns of the diarization as regions (start and end in seconds)."""
    return turns[region_columns].sort_values("start").reset_index(drop=True)


def pad_regions(regions, duration, pad):
    """Widen every region by pad seconds on both sides, inside the recording."""
    start = (regions["start"] - pad).clip(lower=0.0)
    end = (regions["end"] + pad).clip(upper=duration)
    return regions.assign(start=start, end=end)


def pad_and_merge(regions, duration, pad, merge_gap):
    """Widen the regions and join those that are closer than merge_gap seconds."""
    merged = []
    for row in pad_regions(regions, duration, pad).sort_values("start").itertuples():
        close = bool(merged) and row.start - merged[-1]["end"] <= merge_gap
        if close:
            merged[-1]["end"] = max(merged[-1]["end"], row.end)
        else:
            merged.append({"start": row.start, "end": row.end})
    return pd.DataFrame(merged, columns=region_columns)
