import pandas as pd

from core.feature_stability import concat_audio, marker_row
from core.fragment_methods import audio_row, count_words, piece_seconds
from core.session_pipeline import sample_rate
from core.voice_analysis import voice_analysis_config as config
from core.voice_analysis.session_features import make_smile


def segment_units(segments):
    """Return one unit per segment: its id, speaker and a single (start, end) span."""
    units = []
    for seg in segments:
        span = (seg["start"], seg["end"])
        units.append({"id": seg["id"], "speaker": seg["speaker"], "spans": [span]})
    return units


def unit_seconds(unit):
    """Return the total length of the spans of a unit."""
    return sum(piece_seconds(span) for span in unit["spans"])


def unit_words(unit, segments):
    """Return the number of words in all spans of a unit."""
    return sum(count_words(segments, *span) for span in unit["spans"])


def empty_markers():
    """Return a row of markers without values."""
    return marker_row(None).to_dict()


def compute_markers(smile, signal, unit, segments):
    """Return the markers of the joined spans of one unit (empty when openSMILE fails)."""
    audio = concat_audio(signal, sample_rate, unit["spans"])
    words = unit_words(unit, segments)
    try:
        row = audio_row(smile, audio, sample_rate, audio, words)
    except ValueError:
        return empty_markers()
    return marker_row(row).to_dict()


def unit_row(smile, signal, unit, segments, min_sec):
    """Return info and markers of one unit; a too short unit gets empty markers."""
    seconds = unit_seconds(unit)
    info = {"unit_id": unit["id"], "speaker": unit["speaker"], "used_sec": seconds}
    if seconds < min_sec:
        return {**info, **empty_markers()}
    return {**info, **compute_markers(smile, signal, unit, segments)}


def unit_markers(signal, units, segments, min_sec=None):
    """Return a table with the markers of every unit (one row per unit)."""
    min_sec = min_sec or config.min_turn_sec
    smile = make_smile()
    rows = [unit_row(smile, signal, unit, segments, min_sec) for unit in units]
    return pd.DataFrame(rows)


def segment_markers(signal, segments, turns=None):
    """Return the markers per segment (column segment_id); fits Result.add_features."""
    units = segment_units(segments)
    table = unit_markers(signal, units, segments)
    return table.rename(columns={"unit_id": "segment_id"}).drop(columns=["speaker", "used_sec"])
