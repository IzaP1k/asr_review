from itertools import pairwise

import numpy as np
import pandas as pd

from core import config as paths
from core import voice_utils as vu
from core.compare_inputs import subtract_spans
from core.fragment_methods import (
    audio_row,
    clean_piece,
    count_words,
    middle_piece,
    piece_seconds,
    try_row,
)
from core.session_pipeline import (
    load_session,
    load_wav,
    mark_overlap,
    overlap_spans,
)
from core.speech_regions import pad_and_merge
from core.voice_analysis import voice_analysis_config as config
from core.voice_analysis.session_features import markers_table

marker_names = list(config.arousal_signs)


def reference_words(row):
    """Return word times spread evenly over a reference utterance (the reference has no word times)."""
    count = max(int(row.n_words), 1)
    step = (row.end - row.start) / count
    return [{"w": "x", "start": row.start + i * step, "end": row.start + (i + 1) * step, "conf": None} for i in range(count)]


def reference_segments(csv_path):
    """Return the reference utterances in the structure of the pipeline segments."""
    table = pd.read_csv(csv_path).sort_values("start").reset_index(drop=True)
    segments = []
    for index, row in enumerate(table.itertuples()):
        entry = {"id": index, "speaker": row.speaker, "start": row.start, "end": row.end, "text": row.text}
        segments.append({**entry, "words": reference_words(row), "overlap": False, "overlap_with": []})
    return segments


def reference_turns(rttm_path):
    """Return the speaker turns of an RTTM file as a table with start, end and speaker."""
    columns = {3: "start", 4: "duration", 7: "speaker"}
    table = pd.read_csv(rttm_path, sep=r"\s+", header=None, usecols=list(columns)).rename(columns=columns)
    return table.assign(end=table["start"] + table["duration"])[["start", "end", "speaker"]]


def has_reference(name):
    """Tell if the meeting has a reference transcript and turns."""
    csv_path = paths.ami_test / f"{name}.csv"
    rttm_path = paths.ami_test / f"{name}.rttm"
    return csv_path.exists() and rttm_path.exists()


def load_meeting(name, min_overlap):
    """Return (signal, segments, turns, source); the reference is used when it exists, else option C."""
    if has_reference(name):
        signal = load_wav(paths.ami_test / f"{name}.wav")
        segments = reference_segments(paths.ami_test / f"{name}.csv")
        turns = reference_turns(paths.ami_test / f"{name}.rttm")
        return signal, mark_overlap(segments, turns, min_overlap), turns, "reference"
    signal = load_wav(paths.processed / "ami_clip" / f"{name}.wav")
    segments, _, _ = load_session(paths.sessions_c_out, name)
    turns = pd.read_csv(paths.sessions_c_out / f"{name}_turns.csv")
    return signal, segments, turns, "option_c"


def cached(name, build):
    """Return the table saved under name in the checks folder, or build it and save it."""
    path = config.checks_out / f"{name}.csv"
    if path.exists() and not config.recompute:
        return pd.read_csv(path)
    table = build()
    config.checks_out.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def overlap_kind(seg, spans):
    """Return (share of the segment covered by other speakers, none / partial / full)."""
    if spans.empty:
        return 0.0, "none"
    merged = pad_and_merge(spans, seg["end"], 0.0, 0.0)
    share = float((merged["end"] - merged["start"]).sum() / (seg["end"] - seg["start"]))
    if share >= config.full_overlap_share:
        return share, "full"
    return share, "partial"


def clean_pieces(seg, spans):
    """Return all (start, end) parts of the segment without overlap that are at least min_piece_sec long."""
    whole = pd.DataFrame({"start": [seg["start"]], "end": [seg["end"]]})
    parts = subtract_spans(whole, spans)
    long_enough = (parts["end"] - parts["start"]) >= config.min_piece_sec
    return [(row.start, row.end) for row in parts[long_enough].itertuples()]


def concat_audio(signal, rate, pieces):
    """Join the audio of the pieces one after another."""
    if not pieces:
        return np.zeros(0, dtype="float32")
    return np.concatenate([vu.cut(signal, rate, *piece) for piece in pieces])


def overlap_overview(segments, turns, min_overlap):
    """Return one row per segment: its overlap share and kind, and the clean seconds (longest part and all parts)."""
    rows = []
    for seg in segments:
        spans = overlap_spans(seg, turns, min_overlap)
        share, kind = overlap_kind(seg, spans)
        pieces = clean_pieces(seg, spans)
        rows.append(
            {
                "segment_id": seg["id"],
                "speaker": seg["speaker"],
                "start": seg["start"],
                "length": seg["end"] - seg["start"],
                "overlap_share": share,
                "overlap_kind": kind,
                "longest_clean_sec": max([piece_seconds(piece) for piece in pieces], default=0.0),
                "all_clean_sec": sum(piece_seconds(piece) for piece in pieces),
            }
        )
    return pd.DataFrame(rows)


def kind_summary(overview):
    """Return the number of segments and their seconds for every overlap kind."""
    grouped = overview.groupby("overlap_kind")["length"]
    return pd.DataFrame({"segments": grouped.size(), "seconds": grouped.sum().round(1)})


def marker_status(smile, audio, rate, words):
    """Return {marker: ok / empty / error} for the audio."""
    try:
        row = audio_row(smile, audio, rate, audio, words)
    except (ValueError, RuntimeError):
        return dict.fromkeys(marker_names, "error")
    values = markers_table(pd.DataFrame([row])).iloc[0]
    return {name: "empty" if pd.isna(values[name]) else "ok" for name in marker_names}


def status_row(smile, signal, rate, seg, pieces, segments):
    """Return the status of every marker for the audio made of the pieces of one segment."""
    info = {"segment_id": seg["id"], "speaker": seg["speaker"], "start": seg["start"], "text": seg["text"]}
    audio = concat_audio(signal, rate, pieces)
    info["used_sec"] = len(audio) / rate
    if not pieces:
        return {**info, **dict.fromkeys(marker_names, "no_audio")}
    words = sum(count_words(segments, *piece) for piece in pieces)
    return {**info, **marker_status(smile, audio, rate, words)}


def status_table(smile, signal, rate, segments, turns, min_overlap, mode):
    """Compute the markers on the clean part of every segment as it is; mode is 'longest' or 'concat'."""
    rows = []
    for seg in segments:
        pieces = clean_pieces(seg, overlap_spans(seg, turns, min_overlap))
        if mode == "longest" and pieces:
            pieces = [max(pieces, key=piece_seconds)]
        rows.append(status_row(smile, signal, rate, seg, pieces, segments))
    return pd.DataFrame(rows)


def bad_share(table):
    """Return the percent of rows in which every marker is not ok."""
    return 100 * (table[marker_names] != "ok").mean()


def status_summary(table):
    """Return the percent of not ok markers (rows) for segments with clean audio, per group of audio length."""
    table = table[table["used_sec"] > 0]
    groups = pd.cut(table["used_sec"], list(config.length_bins_sec), right=False)
    by_group = table.groupby(groups, observed=True).apply(bad_share, include_groups=False).T
    by_group.columns = [f"{interval.left}-{interval.right} s" for interval in by_group.columns]
    return by_group.assign(all=bad_share(table)).round(1)


def problem_segments(table):
    """Return the segments in which at least one marker is not ok, with the names of those markers."""
    bad = table[marker_names] != "ok"
    names = [", ".join(bad.columns[flags]) for flags in bad.to_numpy()]
    return table.assign(bad_markers=names)[bad.any(axis=1)][["segment_id", "speaker", "start", "used_sec", "bad_markers", "text"]]


def long_clean_pieces(segments, turns, min_overlap, min_sec):
    """Return (segment, longest clean part) for segments whose clean part is at least min_sec long."""
    found = []
    for seg in segments:
        piece = clean_piece(seg, overlap_spans(seg, turns, min_overlap))
        if piece_seconds(piece) >= min_sec:
            found.append((seg, piece))
    return found


def pick_long_pieces(segments, turns, min_overlap):
    """Return up to max_pieces_per_meeting random long clean parts; shorter ones are used when there are too few."""
    found = long_clean_pieces(segments, turns, min_overlap, config.long_piece_sec)
    if len(found) < config.min_long_pieces:
        found = long_clean_pieces(segments, turns, min_overlap, config.fallback_long_piece_sec)
    rng = np.random.default_rng(config.random_state)
    keep = min(len(found), config.max_pieces_per_meeting)
    chosen = sorted(rng.choice(len(found), size=keep, replace=False))
    return [found[index] for index in chosen]


def held_out_need():
    """Return the shortest clean part that holds the test zone, the gap and the truth part."""
    return config.window_zone_sec + config.window_margin_sec + config.truth_min_sec


def split_piece(piece):
    """Return (zone for the test pieces, part that gives the truth); the two do not overlap."""
    zone_end = piece[0] + config.window_zone_sec
    truth_start = zone_end + config.window_margin_sec
    return (piece[0], zone_end), (truth_start, piece[1])


def pick_held_out_pieces(segments, turns, min_overlap):
    """Return up to max_pieces_per_meeting random long clean parts, each split into (segment, zone, truth part)."""
    found = long_clean_pieces(segments, turns, min_overlap, held_out_need())
    if not found:
        return []
    rng = np.random.default_rng(config.random_state)
    keep = min(len(found), config.max_pieces_per_meeting)
    chosen = sorted(rng.choice(len(found), size=keep, replace=False))
    return [(found[index][0], *split_piece(found[index][1])) for index in chosen]


def random_windows(piece, length, rng):
    """Return window_repeats random (start, end) windows of the given length inside the piece."""
    room = piece_seconds(piece) - length
    if room <= 0:
        return [piece]
    starts = piece[0] + rng.uniform(0, room, size=config.window_repeats)
    return [(float(start), float(start + length)) for start in starts]


def marker_row(row):
    """Return the markers of a feature row and its Odyssey outputs (all empty for None)."""
    row = row or {}
    markers = markers_table(pd.DataFrame([row])).iloc[0]
    emotion = pd.Series({name: row.get(name, np.nan) for name in config.emotion_order})
    return pd.concat([markers, emotion])


def truth_table(smile, signal, rate, pairs, segments, predictor=None):
    """Return the markers of every whole long clean part, one row per segment."""
    rows = []
    for seg, piece in pairs:
        whole = vu.cut(signal, rate, *piece)
        row = marker_row(audio_row(smile, whole, rate, whole, count_words(segments, *piece), predictor))
        rows.append(row.to_frame().T.assign(segment_id=seg["id"]))
    return pd.concat(rows, ignore_index=True)


def window_table(smile, signal, rate, pairs, segments):
    """Return the markers of random windows of every length (grid) cut from the long clean parts."""
    rng = np.random.default_rng(config.random_state)
    rows = []
    for seg, piece in pairs:
        for length in config.length_grid_sec:
            for window in random_windows(piece, length, rng):
                row = try_row(smile, signal, rate, window, segments)
                values = marker_row(row).to_frame().T
                rows.append(values.assign(segment_id=seg["id"], length=length, failed=row is None))
    return pd.concat(rows, ignore_index=True)


def spread_of(truth):
    """Return the standard deviation of every marker between the whole long parts."""
    return truth[marker_names].astype(float).std()


def length_tables(windows, truth):
    """Return empty percent, median error and noise of every marker (rows) per window length (columns)."""
    spread = spread_of(truth)
    real = truth.set_index("segment_id")[marker_names].astype(float)
    base = real.reindex(windows["segment_id"]).to_numpy()
    diff = (windows[marker_names].astype(float).to_numpy() - base) / spread.to_numpy()
    diff = pd.DataFrame(diff, columns=marker_names)
    lengths = windows["length"].to_numpy()
    empty = 100 * windows[marker_names].isna().groupby(windows["length"]).mean()
    return {
        "empty_pct": empty.T.round(1),
        "error": diff.abs().groupby(lengths).median().T.round(2),
        "noise": diff.groupby(lengths).std().T.round(2),
    }


def minimal_length(tables):
    """Return the shortest window length per marker with few empty values and a small error (NaN when none)."""
    good_empty = tables["empty_pct"] <= config.max_empty_pct
    good_error = tables["error"] <= config.max_marker_error
    ok = good_empty & good_error
    return ok.idxmax(axis=1).where(ok.any(axis=1))


def stability_table(windows, truth):
    """Return the scatter of a marker between windows of one long part, divided by its spread between parts."""
    inside = windows.groupby(["segment_id", "length"])[marker_names].std().groupby("length").mean()
    return (inside / spread_of(truth)).T.round(2)


def gap_chunks(turns, duration):
    """Return the stretches of the recording in which nobody speaks."""
    speech = pad_and_merge(turns[["start", "end"]], duration, 0.0, 0.0)
    whole = pd.DataFrame({"start": [0.0], "end": [duration]})
    return subtract_spans(whole, speech)


def other_speaker_chunks(turns, speaker):
    """Return the stretches in which only speakers other than the given one talk."""
    others = turns[turns["speaker"] != speaker][["start", "end"]]
    own = turns[turns["speaker"] == speaker][["start", "end"]]
    if own.empty:
        return others.reset_index(drop=True)
    return subtract_spans(others, own)


def pick_chunk(chunks, length, rng):
    """Return a random (start, end) piece of the given length from the chunks long enough, or None."""
    sizes = chunks["end"] - chunks["start"]
    fits = chunks[sizes >= length]
    if fits.empty:
        return None
    row = fits.iloc[int(rng.integers(len(fits)))]
    start = row["start"] + rng.uniform(0, row["end"] - row["start"] - length)
    return float(start), float(start + length)


def mixed_audio(signal, rate, window, chunk):
    """Return the window with its last part replaced by the chunk (the chunk is contamination_share long)."""
    keep = (window[1] - window[0]) - (chunk[1] - chunk[0])
    own = vu.cut(signal, rate, window[0], window[0] + keep)
    return np.concatenate([own, vu.cut(signal, rate, *chunk)])


def context_rows(smile, signal, rate, seg, piece, length, chunks, segments, rng):
    """Return the markers of a clean window and of the same window with a part of another speaker or of silence."""
    window = middle_piece(piece, length)
    words = count_words(segments, *window)
    part = length * config.contamination_share
    rows = {"clean": audio_row(smile, vu.cut(signal, rate, *window), rate, vu.cut(signal, rate, *window), words)}
    for kind, source in chunks.items():
        chunk = pick_chunk(source, part, rng)
        if chunk is None:
            continue
        audio = mixed_audio(signal, rate, window, chunk)
        rows[kind] = audio_row(smile, audio, rate, audio, words)
    return rows


def context_table(smile, signal, rate, pairs, segments, turns, lengths):
    """Return the markers of clean windows and of windows with another speaker or silence mixed in."""
    rng = np.random.default_rng(config.random_state)
    silence = gap_chunks(turns, len(signal) / rate)
    rows = []
    for seg, piece in pairs:
        chunks = {"other_speaker": other_speaker_chunks(turns, seg["speaker"]), "silence": silence}
        for length in lengths:
            if piece_seconds(piece) < length:
                continue
            found = context_rows(smile, signal, rate, seg, piece, length, chunks, segments, rng)
            for kind, row in found.items():
                values = marker_row(row).to_frame().T
                rows.append(values.assign(segment_id=seg["id"], length=length, kind=kind))
    return pd.concat(rows, ignore_index=True)


def context_shift(table, truth):
    """Return the mean change of every marker (rows) caused by another speaker or silence, per window length."""
    spread = spread_of(truth)
    clean = table[table["kind"] == "clean"].set_index(["segment_id", "length"])[marker_names]
    result = {}
    for kind in ("other_speaker", "silence"):
        mixed = table[table["kind"] == kind].set_index(["segment_id", "length"])[marker_names]
        diff = (mixed - clean.reindex(mixed.index)) / spread
        result[kind] = diff.abs().groupby("length").mean().T.round(2)
    return pd.concat(result, axis=1)


def segments_before(segments, seconds):
    """Return the segments that start before the given second of the meeting."""
    return [seg for seg in segments if seg["start"] < seconds]


def decision_table(tables, minimal, best, length):
    """Return per marker: the minimal length, empty percent and error at the given length, and the best method."""
    return pd.DataFrame(
        {
            "min_sec": minimal,
            f"empty_pct_{length}s": tables["empty_pct"][length],
            f"error_{length}s": tables["error"][length],
            f"best_method_{length}s": best[length],
        }
    )


def level_db(audio):
    """Return the loudness of the audio in dB."""
    return 20 * np.log10(np.sqrt(np.mean(audio**2)) + 1e-10)


def centroid_hz(audio, rate):
    """Return the spectral centroid (brightness) of the audio in Hz."""
    spectrum = np.abs(np.fft.rfft(audio))
    freqs = np.fft.rfftfreq(len(audio), 1 / rate)
    return float((spectrum * freqs).sum() / (spectrum.sum() + 1e-10))


def window_jump(before, after, rate):
    """Return the absolute change of level (dB) and of brightness (Hz) from one window to the next."""
    return {
        "level_db": abs(level_db(after) - level_db(before)),
        "centroid_hz": abs(centroid_hz(after, rate) - centroid_hz(before, rate)),
    }


def splice_jumps(signal, rate, segments, turns, min_overlap):
    """Return the jump at every joint between two clean pieces of one segment."""
    size = int(config.splice_window_sec * rate)
    rows = []
    for seg in segments:
        pieces = clean_pieces(seg, overlap_spans(seg, turns, min_overlap))
        for first, second in pairwise(pieces):
            before = vu.cut(signal, rate, *first)[-size:]
            after = vu.cut(signal, rate, *second)[:size]
            rows.append({"segment_id": seg["id"], **window_jump(before, after, rate)})
    return pd.DataFrame(rows, columns=["segment_id", "level_db", "centroid_hz"])


def natural_jumps(signal, rate, segments, turns, min_overlap):
    """Return the jump between neighbouring windows inside continuous clean audio (what a joint should look like)."""
    size = int(config.splice_window_sec * rate)
    rng = np.random.default_rng(config.random_state)
    long_enough = [piece for seg, piece in long_clean_pieces(segments, turns, min_overlap, 1.0)]
    rows = []
    for _ in range(config.natural_pairs):
        piece = long_enough[int(rng.integers(len(long_enough)))]
        start = rng.uniform(piece[0], piece[1] - 2 * config.splice_window_sec)
        audio = vu.cut(signal, rate, start, start + 2 * config.splice_window_sec)
        rows.append(window_jump(audio[:size], audio[size : 2 * size], rate))
    return pd.DataFrame(rows)


def splice_summary(splices, natural):
    """Return the median jump at joints and in continuous audio, and the share of joints above the natural 90th percentile."""
    result = {}
    for column in ("level_db", "centroid_hz"):
        limit = natural[column].quantile(0.9)
        result[column] = {
            "joints": len(splices),
            "median_at_joint": splices[column].median(),
            "median_natural": natural[column].median(),
            "natural_p90": limit,
            "joints_above_p90_pct": 100 * (splices[column] > limit).mean(),
        }
    return pd.DataFrame(result).T.round(1)
