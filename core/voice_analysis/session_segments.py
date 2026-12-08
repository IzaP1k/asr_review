import numpy as np
import pandas as pd

from core.voice_analysis import voice_analysis_config as config

fragment_columns = [
    "fragment_id",
    "speaker",
    "start",
    "end",
    "text",
    "overlap",
    "segment_ids",
    "pause_sec",
]
gap_columns = ["start", "end", "duration", "speaker_before", "speaker_after", "kind"]


def segments_table(segments):
    """Return the ASR segments of one session as a table with a segment_id."""
    table = pd.DataFrame(segments)
    table.insert(0, "segment_id", range(len(table)))
    return table[["segment_id", "speaker", "start", "end", "text", "overlap"]]


def starts_new(current, row, max_gap, max_len):
    """Tell if the segment cannot be glued to the current fragment."""
    if current is None or row.overlap or current["overlap"]:
        return True
    if row.speaker != current["speaker"]:
        return True
    too_far = row.start - current["end"] > max_gap
    too_long = row.end - current["start"] > max_len
    return too_far or too_long


def new_fragment(row):
    """Start a fragment from one segment."""
    return {
        "speaker": row.speaker,
        "start": row.start,
        "end": row.end,
        "text": row.text,
        "overlap": bool(row.overlap),
        "segment_ids": [row.segment_id],
        "pause_sec": 0.0,
    }


def add_to_fragment(current, row):
    """Glue a segment to the fragment and count the pause before it."""
    current["pause_sec"] += max(row.start - current["end"], 0.0)
    current["end"] = max(current["end"], row.end)
    current["text"] += " " + row.text
    current["segment_ids"].append(row.segment_id)


def merge_segments(table, max_gap, max_len):
    """Glue following segments of one speaker into fragments; overlap segments stay alone."""
    fragments = []
    current = None
    for row in table.sort_values("start").itertuples():
        if starts_new(current, row, max_gap, max_len):
            current = new_fragment(row)
            fragments.append(current)
        else:
            add_to_fragment(current, row)
    result = pd.DataFrame(fragments, columns=fragment_columns[1:])
    result.insert(0, "fragment_id", range(len(result)))
    return result


def gap_kind(before, after):
    """Name the silence: at an edge, at a speaker change or inside one speaker's talk."""
    if before is None or after is None:
        return "edge"
    if before != after:
        return "switch"
    return "same_speaker"


def gap_row(start, end, before, after):
    """Return one silence between two fragments, or at an edge of the recording."""
    return {
        "start": start,
        "end": end,
        "duration": end - start,
        "speaker_before": before,
        "speaker_after": after,
        "kind": gap_kind(before, after),
    }


def find_gaps(fragments, duration):
    """Return the silences that no fragment covers: between fragments and at both edges."""
    rows = []
    covered = 0.0
    before = None
    for row in fragments.sort_values("start").itertuples():
        if row.start > covered:
            rows.append(gap_row(covered, row.start, before, row.speaker))
        if row.end >= covered:
            covered, before = row.end, row.speaker
    if duration > covered:
        rows.append(gap_row(covered, duration, before, None))
    return pd.DataFrame(rows, columns=gap_columns)


def add_skip_reason(fragments):
    """Mark fragments without voice features: overlap of speakers or too short."""
    short = (fragments["end"] - fragments["start"]) < config.min_turn_sec
    reason = np.select([fragments["overlap"], short], ["overlap", "short"], default="")
    return fragments.assign(skip_reason=reason)
