import numpy as np
import pandas as pd


def frame_times(duration, frame_sec):
    """Return the start times of the frames of a clip."""
    return np.arange(0.0, duration, frame_sec)


def spans_mask(spans, times, frame_sec):
    """Return True for every frame whose middle lies inside one of the spans (start, end)."""
    middles = times + frame_sec / 2
    mask = np.zeros(len(times), dtype=bool)
    for start, end in spans:
        inside = (middles >= start) & (middles < end)
        mask = mask | inside
    return mask


def mask_spans(mask, times, frame_sec):
    """Return the runs of True frames as a table with start and end."""
    rows = []
    for index, value in enumerate(mask):
        if not value:
            continue
        start = float(times[index])
        joined = bool(rows) and abs(rows[-1]["end"] - start) < 1e-6
        if joined:
            rows[-1]["end"] = start + frame_sec
        else:
            rows.append({"start": start, "end": start + frame_sec})
    return pd.DataFrame(rows, columns=["start", "end"])


def table_spans(table):
    """Return the (start, end) pairs of a table."""
    return list(zip(table["start"], table["end"]))


def pair_overlaps(turns):
    """Return the times in which turns of two different speakers overlap."""
    rows = []
    ordered = turns.sort_values("start").to_dict("records")
    for index, first in enumerate(ordered):
        for second in ordered[index + 1 :]:
            if second["speaker"] == first["speaker"]:
                continue
            start = max(first["start"], second["start"])
            end = min(first["end"], second["end"])
            if end > start:
                rows.append({"start": start, "end": end})
    return pd.DataFrame(rows, columns=["start", "end"])


def mask_agreement(first, second):
    """Return how well two frame masks agree: share of equal frames and IoU of the True frames."""
    union = (first | second).sum()
    common = (first & second).sum()
    iou = common / union if union else np.nan
    return {"agreement": float((first == second).mean()), "iou": float(iou)}
