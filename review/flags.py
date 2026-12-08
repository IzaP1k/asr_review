import pandas as pd

flag_columns = ["segment_id", "start", "end", "kind", "detail"]


def segment_flags(table, segments, kind, detail_column):
    """Return the flagged rows of a segment table as flags with the segment times."""
    flagged = table[table["flag"] != ""] if "flag" in table else table
    times = segments.set_index("segment_id")[["start", "end"]]
    rows = []
    for row in flagged.itertuples():
        start, end = times.loc[row.segment_id]
        detail = f"{getattr(row, 'flag', kind)}: {getattr(row, detail_column)}"
        rows.append({"segment_id": row.segment_id, "start": start, "end": end, "kind": kind, "detail": detail})
    return pd.DataFrame(rows, columns=flag_columns)


def span_flags(spans, kind, detail_column=None):
    """Return spans (start, end) as flags without a segment."""
    rows = []
    for row in spans.itertuples():
        detail = getattr(row, detail_column) if detail_column else kind
        rows.append({"segment_id": None, "start": row.start, "end": row.end, "kind": kind, "detail": str(detail)})
    return pd.DataFrame(rows, columns=flag_columns)


def all_flags(parts):
    """Return all flags in one table sorted by time."""
    filled = [part for part in parts if len(part)]
    if not filled:
        return pd.DataFrame(columns=flag_columns)
    return pd.concat(filled, ignore_index=True).sort_values("start").reset_index(drop=True)


def touches(flag, seg):
    """Tell if a flag belongs to a segment: the same id, or a span without a segment inside its time."""
    if pd.notna(flag["segment_id"]):
        return int(flag["segment_id"]) == seg["segment_id"]
    return flag["start"] < seg["end"] and flag["end"] > seg["start"]


def flag_key(flag):
    """Return a stable id of a flag (kind, times and detail), used to save the verdicts of people."""
    return f"{flag['kind']}|{flag['start']:.2f}|{flag['end']:.2f}|{flag['detail']}"


def flag_entry(flag):
    """Return a flag as shown on the page."""
    entry = {key: flag[key] for key in ["kind", "detail", "start", "end"]}
    return {"key": flag_key(flag), **entry}


def segment_entry(seg, texts, flags):
    """Return one chat bubble: segment, texts of the other models and its flags."""
    own = [flag_entry(flag) for flag in flags if touches(flag, seg)]
    others = {key: value for key, value in texts.items() if key != "segment_id"}
    entry = {key: seg[key] for key in ["segment_id", "speaker", "start", "end", "text"]}
    entry["overlap_id"] = None if pd.isna(seg["overlap_id"]) else int(seg["overlap_id"])
    return {**entry, "models": others, "flags": own}


def loose_flags(flags, segments):
    """Return the span flags that touch no segment (e.g. a loud moment in a pause)."""
    loose = []
    for flag in flags:
        inside = any(touches(flag, seg) for seg in segments)
        if not inside:
            loose.append(flag_entry(flag))
    return loose


def chat_data(clip, segments, texts, flags):
    """Return the data of the review page: clip, chat bubbles and flags outside the bubbles."""
    seg_rows = segments.to_dict("records")
    text_rows = texts.set_index("segment_id").to_dict("index")
    flag_rows = flags.to_dict("records")
    bubbles = []
    for seg in seg_rows:
        own_texts = text_rows.get(seg["segment_id"], {})
        bubbles.append(segment_entry(seg, own_texts, flag_rows))
    info = {"name": clip["name"], "wav": str(clip["wav"]), "start": clip["start"], "sec": clip["sec"]}
    return {"clip": info, "segments": bubbles, "loose": loose_flags(flag_rows, seg_rows)}
