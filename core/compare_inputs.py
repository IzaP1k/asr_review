from itertools import pairwise

import numpy as np
import pandas as pd

from core import config
from core import voice_utils as vu
from core.session_pipeline import (
    describe_turns,
    linked_groups,
    overlap_turns,
    sentence_end,
)
from core.speech_regions import pad_and_merge, region_columns


def whole_recording(signal, rate):
    """Return one region that covers the whole recording."""
    return pd.DataFrame({"start": [0.0], "end": [len(signal) / rate]})


def regions_signal(signal, rate, regions):
    """Join the audio of the regions into one signal (this is what Whisper hears)."""
    parts = [vu.cut(signal, rate, row.start, row.end) for row in regions.itertuples()]
    if not parts:
        return np.zeros(0, dtype="float32")
    return np.concatenate(parts)


def silence_share(signal, rate, regions):
    """Return seconds sent to Whisper, their share of the recording and the silence in them."""
    heard = regions_signal(signal, rate, regions)
    seconds = len(heard) / rate
    result = {"regions": len(regions), "audio_sec": seconds, "audio_pct": 100 * len(heard) / len(signal)}
    if seconds < 1:
        return {**result, "silence_ratio": 0.0, "n_pauses": 0}
    pauses = vu.pause_features(heard, rate)
    return {**result, "silence_ratio": pauses["silence_ratio"], "n_pauses": int(pauses["n_pauses"])}


def is_stretched(words):
    """Tell for each word if it is longer than long_word_sec (Whisper stretched it over silence)."""
    return (words["end"] - words["start"]) > config.long_word_sec


def speech_spans(words, duration):
    """Return stretches of speech: words (without stretched ones) joined when closer than speech_gap_sec."""
    normal = words[~is_stretched(words)]
    return pad_and_merge(normal[region_columns], duration, 0.0, config.speech_gap_sec)


def stretched_spans(words):
    """Return the times of the stretched words."""
    return words[is_stretched(words)][region_columns].reset_index(drop=True)


def subtract_spans(spans, others):
    """Return the parts of spans that no span from others covers."""
    parts = []
    ordered = others.sort_values("start")
    for row in spans.itertuples():
        start = row.start
        for other in ordered.itertuples():
            ends_before = other.end <= start
            starts_after = other.start >= row.end
            if ends_before or starts_after:
                continue
            if other.start > start:
                parts.append((start, other.start))
            start = max(start, other.end)
        if start < row.end:
            parts.append((start, row.end))
    return pd.DataFrame(parts, columns=region_columns)


def unique_spans(name, spans, duration):
    """Return the stretches of speech that only the method 'name' found (at least unique_min_sec long)."""
    others = [table for other, table in spans.items() if other != name]
    union = pad_and_merge(pd.concat(others), duration, 0.0, 0.0)
    parts = subtract_spans(spans[name], union)
    long_enough = (parts["end"] - parts["start"]) >= config.unique_min_sec
    return parts[long_enough].reset_index(drop=True)


def window_text(words, start, end):
    """Return the words that start inside the window; a star marks a stretched word."""
    inside = words[(words["start"] >= start) & (words["start"] < end)]
    marks = np.where(is_stretched(inside), "*", "")
    return " ".join(inside["text"] + marks)


def input_share(start, end, regions):
    """Return the share (0-1) of the window that lies inside the regions sent to Whisper."""
    common = regions["end"].clip(upper=end) - regions["start"].clip(lower=start)
    return min(float(common.clip(lower=0).sum() / (end - start)), 1.0)


def unique_row(name, part, words, regions):
    """Return one unique stretch: its times and, for every method, the words there and the input share."""
    row = {"method": name, "start": part.start, "end": part.end, "sec": round(part.end - part.start, 2)}
    for other in words:
        text = window_text(words[other], part.start, part.end)
        share = input_share(part.start, part.end, regions[other])
        row[other] = f"{text or '—'} ({100 * share:.0f}% in input)"
    return row


def unique_table(unique, words, regions):
    """Return stretches found by one method only, with what the other methods had at that time."""
    rows = []
    for name, parts in unique.items():
        for part in parts.itertuples():
            rows.append(unique_row(name, part, words, regions))
    return pd.DataFrame(rows, columns=["method", "start", "end", "sec", *words])


def span_seconds(spans):
    """Return the total length of the spans in seconds."""
    return float((spans["end"] - spans["start"]).sum())


def version_summary(signal, rate, regions, words, segments):
    """Return counts of words, sentences and segments, and the speech and silence in seconds."""
    duration = len(signal) / rate
    speech = span_seconds(speech_spans(words, duration))
    heard = silence_share(signal, rate, regions)
    return {
        "words": len(words),
        "sentences": int(words["text"].str.endswith(sentence_end).sum()),
        "segments": len(segments),
        "stretched_words": int(is_stretched(words).sum()),
        "speech_sec": round(speech, 1),
        "silence_sec": round(duration - speech, 1),
        "silence_pct": round(100 * (duration - speech) / duration, 1),
        "whisper_audio_sec": round(heard["audio_sec"], 1),
        "whisper_silence_pct": round(100 * heard["silence_ratio"], 1),
    }


def summary_table(signal, rate, regions, words, segments):
    """Return one row per method: words, sentences, speech and silence."""
    rows = {name: version_summary(signal, rate, regions[name], words[name], segments[name]) for name in words}
    return pd.DataFrame(rows).T


def group_row(ids, by_id, turns, min_sec):
    """Return one overlap group: ids, speakers, times, texts and the diarization turns that overlap it."""
    segs = [by_id[i] for i in ids]
    texts = [f"{seg['id']} {seg['speaker']}: {seg['text']}" for seg in segs]
    notes = [f"{seg['id']}: {describe_turns(overlap_turns(seg, turns, min_sec))}" for seg in segs]
    return {
        "ids": ids,
        "speakers": sorted({seg["speaker"] for seg in segs}),
        "start": min(seg["start"] for seg in segs),
        "end": max(seg["end"] for seg in segs),
        "texts": " | ".join(texts),
        "diarization": "; ".join(note for note in notes if not note.endswith(": ")),
    }


def overlap_groups(segments, turns, min_sec):
    """Return a table of groups of segments that overlap each other (a list of linked ids per row)."""
    by_id = {seg["id"]: seg for seg in segments}
    rows = [group_row(ids, by_id, turns, min_sec) for ids in linked_groups(segments)]
    return pd.DataFrame(rows, columns=["ids", "speakers", "start", "end", "texts", "diarization"])


def event_windows(groups, duration):
    """Join the times of overlap groups of all methods into events (closer than event_gap_sec = one event)."""
    times = pd.concat([table[region_columns] for table in groups.values()])
    return pad_and_merge(times, duration, 0.0, config.event_gap_sec)


def in_window(items, start, end):
    """Return the rows of a table whose time range touches the window."""
    return items[(items["start"] < end) & (items["end"] > start)]


def method_view(table, segments, start, end):
    """Say what a method had in the window: its overlap groups, or its segments when it found no overlap."""
    found = in_window(table, start, end)
    if len(found):
        return " || ".join(found["texts"])
    seen = [seg for seg in segments if seg["start"] < end and seg["end"] > start]
    texts = [f"{seg['id']} {seg['speaker']}: {seg['text']}" for seg in seen]
    return "no overlap: " + (" | ".join(texts) or "no segment")


def overlap_events(groups, segments, duration):
    """Return one row per overlap event with what every method detected at that time."""
    rows = []
    for number, event in enumerate(event_windows(groups, duration).itertuples()):
        row = {"event": number, "start": event.start, "end": event.end}
        for name in groups:
            row[name] = method_view(groups[name], segments[name], event.start, event.end)
        rows.append(row)
    return pd.DataFrame(rows, columns=["event", "start", "end", *groups])


def widen_clip(start, end):
    """Add context around the event and widen it to at least clip_min_sec."""
    start, end = start - config.clip_context_sec, end + config.clip_context_sec
    missing = config.clip_min_sec - (end - start)
    if missing > 0:
        start, end = start - missing / 2, end + missing / 2
    return start, end


def audio_window(start, end, duration):
    """Return (start, end) of a clip of at least clip_min_sec around the event, kept inside the recording."""
    start, end = widen_clip(start, end)
    if start < 0:
        start, end = 0.0, end - start
    if end > duration:
        start, end = start - (end - duration), duration
    return max(start, 0.0), end


def snap_edges(times, tolerance):
    """Sort the times and keep one of those that are closer than tolerance."""
    edges = []
    for time in sorted(times):
        if edges and time - edges[-1] <= tolerance:
            continue
        edges.append(time)
    return edges


def covers_interval(seg, start, end):
    """Tell if the segment covers more than half of the interval."""
    common = min(seg["end"], end) - max(seg["start"], start)
    return common > 0.5 * (end - start)


def interval_cells(name, found):
    """Return the ids, speakers and text of the segments of one method in an interval."""
    texts = [f"{seg['speaker']}: {seg['text']}" for seg in found]
    return {
        f"{name}_ids": ";".join(str(seg["id"]) for seg in found),
        f"{name}_speakers": ";".join(sorted({seg["speaker"] for seg in found})),
        f"{name}_text": " | ".join(texts),
    }


def common_intervals(segments):
    """Return one row per common time interval with the speakers and text of every method in it."""
    times = [time for items in segments.values() for seg in items for time in (seg["start"], seg["end"])]
    edges = snap_edges(times, config.edge_tol_sec)
    rows = []
    for start, end in pairwise(edges):
        found = {name: [s for s in items if covers_interval(s, start, end)] for name, items in segments.items()}
        if not any(found.values()):
            continue
        row = {"start": round(start, 2), "end": round(end, 2), "sec": round(end - start, 2)}
        for name, items in found.items():
            row.update(interval_cells(name, items))
        rows.append(row)
    return pd.DataFrame(rows)
