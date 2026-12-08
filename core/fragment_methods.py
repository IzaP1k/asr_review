import numpy as np
import pandas as pd

from core import voice_utils as vu
from core.compare_inputs import subtract_spans
from core.session_pipeline import overlap_spans
from core.voice_analysis import voice_analysis_config as config
from core.voice_analysis.session_features import (
    extra_columns,
    fragment_features,
    make_smile,
    markers_table,
    pause_columns,
)
from core.voice_analysis.session_segments import merge_segments

window_methods = ("minimal_window", "duplicate", "pad_silence")
check_methods = ("raw_short", *window_methods)


def clean_piece(seg, spans):
    """Return (start, end) of the longest part of the segment without overlap, or None."""
    whole = pd.DataFrame({"start": [seg["start"]], "end": [seg["end"]]})
    pieces = subtract_spans(whole, spans)
    if pieces.empty:
        return None
    longest = (pieces["end"] - pieces["start"]).idxmax()
    return float(pieces.at[longest, "start"]), float(pieces.at[longest, "end"])


def piece_seconds(piece):
    """Return the length of a (start, end) piece, 0 for None."""
    if piece is None:
        return 0.0
    return piece[1] - piece[0]


def free_room(piece, speaker, turns, duration):
    """Return seconds of free audio (before, after) the piece, up to a turn of another speaker or the recording edge."""
    start, end = piece
    other = turns[turns["speaker"] != speaker]
    earlier = other[other["start"] < start]["end"].clip(upper=start)
    later = other[other["end"] > end]["start"].clip(lower=end)
    left = float(earlier.max()) if len(earlier) else 0.0
    right = float(later.min()) if len(later) else duration
    return start - left, right - end


def minimal_window(piece, before, after, min_sec):
    """Return the piece widened by the same time on both sides up to min_sec; None if there is no room."""
    start, end = piece
    missing = min_sec - (end - start)
    if missing <= 0:
        return piece
    if before + after < missing:
        return None
    take_before = min(before, missing / 2)
    take_after = min(after, missing - take_before)
    take_before = min(before, missing - take_after)
    return start - take_before, end + take_after


def duplicate_audio(audio, rate, min_sec):
    """Repeat the whole audio until it is at least min_sec long."""
    if len(audio) == 0:
        return audio
    copies = int(np.ceil(min_sec * rate / len(audio)))
    return np.tile(audio, max(copies, 1))


def pad_silence(audio, rate, min_sec):
    """Add silence (zeros) before and after the audio up to min_sec."""
    missing = max(int(min_sec * rate) - len(audio), 0)
    before = missing // 2
    return np.pad(audio, (before, missing - before))


def count_words(segments, start, end):
    """Count the words of all segments whose middle lies between start and end."""
    count = 0
    for seg in segments:
        for word in seg["words"]:
            middle = (word["start"] + word["end"]) / 2
            if start <= middle <= end:
                count += 1
    return count


def build_audio(method, signal, rate, piece, speaker, turns):
    """Return (audio for openSMILE, original audio, (start, end) of the original) or None when there is no room."""
    part = vu.cut(signal, rate, *piece)
    long_enough = piece_seconds(piece) >= config.min_turn_sec
    if long_enough or method == "raw_short":
        return part, part, piece
    if method == "duplicate":
        return duplicate_audio(part, rate, config.min_turn_sec), part, piece
    if method == "pad_silence":
        return pad_silence(part, rate, config.min_turn_sec), part, piece
    before, after = free_room(piece, speaker, turns, len(signal) / rate)
    window = minimal_window(piece, before, after, config.min_turn_sec)
    if window is None:
        return None
    audio = vu.cut(signal, rate, *window)
    return audio, audio, window


def audio_row(smile, audio, rate, original, word_count, predictor=None):
    """Return openSMILE features of the audio; pauses and speech rate come from the original audio.

    With a predictor the Odyssey outputs (arousal, dominance, valence) of the same audio are added.
    """
    row = smile.process_signal(audio, rate).iloc[0].to_dict()
    row.update(vu.pause_features(original, rate)[pause_columns].to_dict())
    row["words_per_min"] = 60 * word_count / (len(original) / rate)
    if predictor:
        row.update(predictor.predict(audio, rate))
    return row


def skip_reason(piece, spans):
    """Return why a segment has no usable audio: overlap, short, or an empty text when it is usable."""
    if piece_seconds(piece) >= config.min_piece_sec:
        return ""
    return "overlap" if len(spans) else "short"


def segment_row(method, smile, signal, rate, seg, segments, turns, min_overlap):
    """Return (info, features) of one segment for a method; features are empty when it is skipped."""
    spans = overlap_spans(seg, turns, min_overlap)
    piece = clean_piece(seg, spans)
    info = {"method": method, "segment_id": seg["id"], "speaker": seg["speaker"], "start": seg["start"]}
    info.update(end=seg["end"], used_sec=0.0, added_sec=0.0, skip_reason=skip_reason(piece, spans))
    if info["skip_reason"]:
        return info, {}
    built = build_audio(method, signal, rate, piece, seg["speaker"], turns)
    if built is None:
        return {**info, "skip_reason": "no_room"}, {}
    audio, original, window = built
    words = count_words(segments, *window)
    info.update(used_sec=len(audio) / rate, added_sec=len(audio) / rate - piece_seconds(piece))
    return info, audio_row(smile, audio, rate, original, words)


def method_features(method, signal, rate, segments, turns, min_overlap):
    """Return a table with the arousal markers of every segment, computed by one of window_methods."""
    smile = make_smile()
    pairs = [segment_row(method, smile, signal, rate, seg, segments, turns, min_overlap) for seg in segments]
    info = pd.DataFrame([pair[0] for pair in pairs])
    features = pd.DataFrame([pair[1] for pair in pairs])
    return pd.concat([info, markers_table(features)], axis=1)


def merged_features(name, signal, rate, segment_rows, gap, max_len):
    """Return the markers of the fragments made by merge_segments, written for every segment."""
    fragments = merge_segments(segment_rows, gap, max_len)
    features = fragment_features(signal, rate, fragments)
    table = features.explode("segment_ids").rename(columns={"segment_ids": "segment_id"}).reset_index(drop=True)
    table = table.assign(segment_id=table["segment_id"].astype(int))
    lengths = segment_rows.set_index("segment_id")
    segment_sec = (lengths["end"] - lengths["start"]).reindex(table["segment_id"]).to_numpy()
    used = table["end"] - table["start"]
    info = pd.DataFrame(
        {
            "method": name,
            "segment_id": table["segment_id"],
            "speaker": table["speaker"],
            "start": table["start"],
            "end": table["end"],
            "used_sec": used,
            "added_sec": used - segment_sec,
            "skip_reason": table["skip_reason"],
        }
    )
    return pd.concat([info, markers_table(table)], axis=1)


def span_text(spans):
    """Write the spans as '57.36-57.50; 58.00-58.20'."""
    return "; ".join(f"{row.start:.2f}-{row.end:.2f}" for row in spans.itertuples())


def overlap_table(segments, turns, min_overlap):
    """Return the segments with overlap in time: the overlapping times and the clean part that is left."""
    rows = []
    for seg in segments:
        spans = overlap_spans(seg, turns, min_overlap)
        if spans.empty:
            continue
        piece = clean_piece(seg, spans)
        rows.append(
            {
                "id": seg["id"],
                "speaker": seg["speaker"],
                "start": seg["start"],
                "end": seg["end"],
                "overlap_at": span_text(spans),
                "clean_start": None if piece is None else piece[0],
                "clean_end": None if piece is None else piece[1],
                "clean_sec": piece_seconds(piece),
                "text": seg["text"],
            }
        )
    return pd.DataFrame(rows)


def length_check(segments, turns, min_overlap):
    """Return counts that show how many segments are too short for voice features without any fix."""
    lengths = pd.Series([seg["end"] - seg["start"] for seg in segments])
    flagged = pd.Series([seg["overlap"] for seg in segments])
    clean = pd.Series([piece_seconds(clean_piece(seg, overlap_spans(seg, turns, min_overlap))) for seg in segments])
    in_time = pd.Series([len(overlap_spans(seg, turns, min_overlap)) > 0 for seg in segments])
    usable = clean >= config.min_piece_sec
    counts = {
        "segments": len(segments),
        "shorter_than_min_turn_sec": int((lengths < config.min_turn_sec).sum()),
        "marked_overlap (flag)": int(flagged.sum()),
        "overlap_in_time (spans)": int(in_time.sum()),
        "ready_as_is (long enough, no flag)": int(((lengths >= config.min_turn_sec) & ~flagged).sum()),
        "clean_part_long_enough": int((clean >= config.min_turn_sec).sum()),
        "clean_part_needs_fix": int((usable & (clean < config.min_turn_sec)).sum()),
        "clean_part_unusable": int((~usable).sum()),
        "median_segment_sec": round(float(lengths.median()), 2),
        "longest_segment_sec": round(float(lengths.max()), 2),
    }
    return pd.DataFrame({"count": counts})


def method_summary(tables):
    """Return one row per method: how many segments get features, why others are skipped, and the audio length."""
    rows = {}
    for name, table in tables.items():
        used = table[table["skip_reason"].isin([""])]
        reasons = table["skip_reason"].value_counts()
        rows[name] = {
            "with_features": len(used),
            "skipped_overlap": int(reasons.get("overlap", 0)),
            "skipped_short": int(reasons.get("short", 0)),
            "skipped_no_room": int(reasons.get("no_room", 0)),
            "mean_used_sec": round(used["used_sec"].mean(), 2),
            "median_used_sec": round(used["used_sec"].median(), 2),
            "longest_used_sec": round(used["used_sec"].max(), 2),
            "mean_added_sec": round(used["added_sec"].mean(), 2),
        }
    return pd.DataFrame(rows).T


def marker_names():
    """Return the names of the arousal markers."""
    return list(config.arousal_signs)


def common_ids(tables):
    """Return the ids of segments that have features in every method."""
    sets = [set(table.loc[table["skip_reason"].isin([""]), "segment_id"]) for table in tables.values()]
    return set.intersection(*sets)


def marker_means(tables, common=False):
    """Return the mean of every marker (rows) per method (columns); common=True uses the same segments everywhere."""
    columns = {}
    keep = common_ids(tables) if common else None
    for name, table in tables.items():
        used = table[table["skip_reason"].isin([""])]
        if common:
            used = used[used["segment_id"].isin(keep)]
        columns[name] = used[marker_names()].mean()
    return pd.DataFrame(columns)


def short_piece_row(method, smile, signal, rate, seg, piece, segments, turns):
    """Return the markers of a short test piece of the segment made long enough by the method."""
    built = build_audio(method, signal, rate, piece, seg["speaker"], turns)
    if built is None:
        return None
    audio, original, window = built
    return audio_row(smile, audio, rate, original, count_words(segments, *window))


def middle_piece(piece, length=None):
    """Return the (start, end) of a piece of the given length (default test_piece_sec) from the middle of piece."""
    length = length or config.test_piece_sec
    middle = (piece[0] + piece[1]) / 2
    return middle - length / 2, middle + length / 2


def long_pieces(segments, turns, min_overlap):
    """Return (segment, clean piece) for the segments whose clean part is at least test_min_clean_sec long."""
    found = []
    for seg in segments:
        piece = clean_piece(seg, overlap_spans(seg, turns, min_overlap))
        if piece_seconds(piece) >= config.test_min_clean_sec:
            found.append((seg, piece))
    return found


def reconstruction_test(signal, rate, segments, turns, min_overlap):
    """Cut a short piece from long clean segments, fix it by each method, and compare with the whole segment.

    Returns (table of errors: markers x methods, number of segments). An error is the difference of a marker
    from the value of the whole clean part, divided by the spread of that marker between the tested segments.
    """
    smile = make_smile()
    truth, tested = [], {name: [] for name in check_methods}
    for seg, piece in long_pieces(segments, turns, min_overlap):
        whole = vu.cut(signal, rate, *piece)
        truth.append(audio_row(smile, whole, rate, whole, count_words(segments, *piece)))
        for name in check_methods:
            tested[name].append(short_piece_row(name, smile, signal, rate, seg, middle_piece(piece), segments, turns))
    return error_table(truth, tested), len(truth)


def try_row(smile, signal, rate, piece, segments):
    """Return the features of a piece cut from the signal, or None when an extractor fails on it."""
    part = vu.cut(signal, rate, *piece)
    try:
        return audio_row(smile, part, rate, part, count_words(segments, *piece))
    except ValueError:
        return None


def length_summary(rows, error):
    """Return failures, share of complete markers, share of empty openSMILE features and the mean error."""
    frame = pd.DataFrame([row or {} for row in rows])
    smile_part = frame.drop(columns=extra_columns, errors="ignore")
    return {
        "pieces": len(rows),
        "failed": sum(row is None for row in rows),
        "markers_complete_pct": round(100 * markers_table(frame).notna().all(axis=1).mean(), 1),
        "opensmile_empty_pct": round(100 * smile_part.isna().to_numpy().mean(), 1),
        "mean_error": round(float(error), 2),
    }


def short_signal_check(signal, rate, segments, turns, min_overlap):
    """Check which piece lengths (check_lengths_sec) the feature extractors accept, and how close they get.

    Pieces come from the middle of long clean segments; the error is measured against the whole clean part.
    """
    smile = make_smile()
    pairs = long_pieces(segments, turns, min_overlap)
    whole = [vu.cut(signal, rate, *piece) for _, piece in pairs]
    truth = [audio_row(smile, part, rate, part, count_words(segments, *piece)) for part, (_, piece) in zip(whole, pairs)]
    rows = {}
    for length in config.check_lengths_sec:
        rows[length] = [try_row(smile, signal, rate, middle_piece(piece, length), segments) for _, piece in pairs]
    errors = error_table(truth, rows).loc["mean_error"]
    return pd.DataFrame({length: length_summary(rows[length], errors[length]) for length in rows}).T.rename_axis("sec")


def error_table(truth, tested):
    """Return the normalised absolute error of every marker (rows) per method (columns)."""
    real = markers_table(pd.DataFrame(truth))
    spread = real.std()
    errors = {}
    for name, rows in tested.items():
        got = markers_table(pd.DataFrame([row or {} for row in rows]))
        errors[name] = ((got - real).abs() / spread).mean()
    table = pd.DataFrame(errors)
    table.loc["mean_error"] = table.mean()
    return table


def normalised_differences(truth, rows):
    """Return (markers of the short pieces - markers of the whole pieces) / spread between the whole pieces."""
    real = markers_table(pd.DataFrame(truth))
    got = markers_table(pd.DataFrame([row or {} for row in rows]))
    return (got - real) / real.std()


def error_breakdown(diffs, info):
    """Split the differences (length -> pieces x markers) into error, bias, noise per marker and error per piece."""
    by_piece = pd.DataFrame({length: diff.abs().mean(axis=1) for length, diff in diffs.items()})
    return {
        "by_marker": pd.DataFrame({length: diff.abs().mean() for length, diff in diffs.items()}),
        "bias": pd.DataFrame({length: diff.mean() for length, diff in diffs.items()}),
        "noise": pd.DataFrame({length: diff.std() for length, diff in diffs.items()}),
        "by_segment": pd.concat([info, by_piece], axis=1),
    }


def short_signal_errors(signal, rate, segments, turns, min_overlap):
    """Explain the mean_error of short_signal_check: which markers and which segments it comes from.

    Returns tables: by_marker (mean absolute error), bias (systematic shift), noise (scatter) and by_segment.
    Values are in standard deviations of the marker between the whole clean parts; rows are markers (or segments),
    columns are piece lengths in seconds.
    """
    smile = make_smile()
    pairs = long_pieces(segments, turns, min_overlap)
    truth = []
    for _, piece in pairs:
        whole = vu.cut(signal, rate, *piece)
        truth.append(audio_row(smile, whole, rate, whole, count_words(segments, *piece)))
    diffs = {}
    for length in config.check_lengths_sec:
        rows = [try_row(smile, signal, rate, middle_piece(piece, length), segments) for _, piece in pairs]
        diffs[length] = normalised_differences(truth, rows)
    info = pd.DataFrame(
        {
            "segment_id": [seg["id"] for seg, _ in pairs],
            "start": [round(piece[0], 2) for _, piece in pairs],
            "clean_sec": [round(piece_seconds(piece), 2) for _, piece in pairs],
        }
    )
    return error_breakdown(diffs, info)
