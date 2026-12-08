import json
from itertools import combinations
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch

from core.audio_io import load_part, sample_rate, to_mono_16k  # noqa: F401
from core.diarization import load_pipeline, to_table
from core.speech_regions import pad_and_merge, region_columns
from core.transcription import (
    assign_speakers,
    faster_words,
    free_memory,
    is_faster_whisper,
    load_faster_whisper,
    load_whisper,
    remove_repeated_words,
    transcribe_words,
)

sentence_end = (".", "?", "!", "…")


def load_wav(path):
    """Read a wav file as mono float32 at 16 kHz."""
    signal, rate = sf.read(path, dtype="float32")
    return to_mono_16k(signal, rate)


def ignore_step(step):
    """Do nothing; the default progress callback."""


def read_num_speakers(path):
    """Read a CSV with columns file and num_speakers, return {file name: number of speakers}."""
    table = pd.read_csv(path)
    return {name: int(count) for name, count in zip(table["file"], table["num_speakers"])}


def find_wavs(path):
    """Return a list with one wav file, or all wav files from a folder."""
    path = Path(path)
    if path.is_dir():
        return sorted(path.glob("*.wav"))
    return [path]


def speaker_names(labels):
    """Map speaker labels to speaker_1, speaker_2, ... (in label order)."""
    return {label: f"speaker_{i + 1}" for i, label in enumerate(sorted(labels))}


def words_to_segments(words, max_gap):
    """Group words (start, end, text, speaker, optional conf) into sentence-level segments.

    A new segment starts when the speaker changes, after a sentence end, or after a pause longer than max_gap.
    """
    segments = []
    previous = None
    for word in words.itertuples():
        new = previous is None
        if previous is not None:
            new = (
                word.speaker != previous.speaker
                or previous.text.endswith(sentence_end)
                or word.start - previous.end > max_gap
            )
        if new:
            segments.append({"start": word.start, "end": word.end, "speaker": word.speaker, "words": []})
        conf = getattr(word, "conf", None)
        entry = {"w": word.text, "start": round(word.start, 3), "end": round(word.end, 3), "conf": conf}
        segments[-1]["words"].append(entry)
        segments[-1]["end"] = word.end
        previous = word
    for seg in segments:
        seg["text"] = " ".join(entry["w"] for entry in seg["words"])
    return segments


def number_segments(segments):
    """Give each segment an id equal to its position in the session."""
    return [dict(seg, id=index) for index, seg in enumerate(segments)]


def overlapping_ids(seg, segments, min_sec):
    """Return ids of the segments of other speakers that overlap seg for at least min_sec."""
    ids = []
    for other in segments:
        if other["speaker"] == seg["speaker"]:
            continue
        common = min(seg["end"], other["end"]) - max(seg["start"], other["start"])
        if common >= min_sec:
            ids.append(other["id"])
    return ids


def overlap_turns(seg, turns, min_sec):
    """Return the turns of other speakers that overlap seg for at least min_sec, with the overlap in 'common'."""
    other = turns[turns["speaker"] != seg["speaker"]]
    common = other["end"].clip(upper=seg["end"]) - other["start"].clip(lower=seg["start"])
    return other.assign(common=common)[common >= min_sec]


def mark_overlap(segments, turns, min_sec):
    """Set seg['overlap'] if a turn of another speaker overlaps the segment for at least min_sec.

    seg['overlap_with'] lists the ids of the overlapping segments of other speakers (empty if their turn has no words).
    """
    for seg in segments:
        seg["overlap"] = not overlap_turns(seg, turns, min_sec).empty
        seg["overlap_with"] = overlapping_ids(seg, segments, min_sec)
    return segments


def overlap_spans(seg, turns, min_sec):
    """Return the times (start, end) in which turns of other speakers overlap the segment."""
    found = overlap_turns(seg, turns, min_sec)
    start = found["start"].clip(lower=seg["start"])
    end = found["end"].clip(upper=seg["end"])
    return pd.DataFrame({"start": start, "end": end}).reset_index(drop=True)


def collect_group(first, by_id):
    """Return the ids of all segments connected to the first one through overlap_with."""
    group = set()
    todo = [first]
    while todo:
        current = todo.pop()
        if current in group:
            continue
        group.add(current)
        todo.extend(by_id[current]["overlap_with"])
    return group


def linked_groups(segments):
    """Return lists of segment ids that overlap each other; a segment marked without a partner is a group alone."""
    by_id = {seg["id"]: seg for seg in segments}
    marked = [seg["id"] for seg in segments if seg["overlap"] or seg["overlap_with"]]
    seen = set()
    groups = []
    for first in marked:
        if first in seen:
            continue
        group = collect_group(first, by_id)
        seen.update(group)
        groups.append(sorted(group))
    return groups


def number_overlaps(segments):
    """Give every group of segments that overlap each other an overlap_id (in time order).

    seg['overlap_id'] is the id of the group (None without overlap); every segment of a group gets overlap=True.
    """
    by_id = {seg["id"]: seg for seg in segments}
    for seg in segments:
        seg["overlap_id"] = None
    starts = [(min(by_id[i]["start"] for i in ids), ids) for ids in linked_groups(segments)]
    for number, (_, ids) in enumerate(sorted(starts)):
        for seg_id in ids:
            by_id[seg_id]["overlap_id"] = number
            by_id[seg_id]["overlap"] = True
    return segments


def member_overlaps(members):
    """Return the times in which two segments of different speakers are active at once."""
    spans = []
    for first, second in combinations(members, 2):
        if first["speaker"] == second["speaker"]:
            continue
        start = max(first["start"], second["start"])
        end = min(first["end"], second["end"])
        if end > start:
            spans.append((start, end))
    return pd.DataFrame(spans, columns=region_columns)


def overlap_times(members, turns, min_sec):
    """Return the times of one overlap: where turns of other speakers overlap the segments (else where the segments overlap)."""
    found = pd.concat([overlap_spans(seg, turns, min_sec) for seg in members], ignore_index=True)
    if found.empty:
        found = member_overlaps(members)
    return pad_and_merge(found, max(seg["end"] for seg in members), 0.0, 0.0)


def overlap_row(number, ids, by_id, turns, min_sec):
    """Return one row of the overlap table: the overlap id, its segments, speakers and the time it lasted."""
    members = [by_id[i] for i in ids]
    times = overlap_times(members, turns, min_sec)
    others = pd.concat([overlap_turns(seg, turns, min_sec) for seg in members])
    return {
        "overlap_id": number,
        "segment_ids": ids,
        "speakers": sorted({seg["speaker"] for seg in members}),
        "turn_speakers": sorted(set(others["speaker"])),
        "start": round(float(times["start"].min()), 3),
        "end": round(float(times["end"].max()), 3),
        "sec": round(float((times["end"] - times["start"]).sum()), 3),
        "spans": [[round(float(s), 3), round(float(e), 3)] for s, e in zip(times["start"], times["end"])],
    }


def build_overlaps(segments, turns, min_sec):
    """Return the overlap table: one row per overlap_id with its segment ids and the time it lasted."""
    by_id = {seg["id"]: seg for seg in segments}
    numbers = sorted({seg["overlap_id"] for seg in segments if seg["overlap_id"] is not None})
    rows = []
    for number in numbers:
        ids = [seg["id"] for seg in segments if seg["overlap_id"] == number]
        rows.append(overlap_row(number, ids, by_id, turns, min_sec))
    return rows


def build_speakers(labels, names, vectors):
    """Return the speaker table: one row per speaker id with the diarization label and the voice embedding."""
    rows = []
    for index, label in enumerate(labels):
        vector = None if vectors is None else vectors[index].tolist()
        rows.append({"speaker": names[label], "label": label, "embedding": vector})
    return rows


def name_turns(turns, names):
    """Return the turns with the speaker labels replaced by speaker_1, speaker_2, ..."""
    return turns.assign(speaker=turns["speaker"].map(names))


def describe_turns(found):
    """Write the overlapping turns as 'speaker_2 0.55s; speaker_3 0.20s'."""
    parts = [f"{row.speaker} {row.common:.2f}s" for row in found.itertuples()]
    return "; ".join(parts)


def overlap_check(segments, turns, min_sec):
    """Return a table to check overlaps: the segment, its partner ids and texts, and the overlapping diarization turns."""
    by_id = {seg["id"]: seg for seg in segments}
    rows = []
    for seg in segments:
        has_overlap = seg["overlap"] or bool(seg["overlap_with"])
        if not has_overlap:
            continue
        partners = [f"{i} ({by_id[i]['speaker']}): {by_id[i]['text']}" for i in seg["overlap_with"]]
        rows.append(
            {
                "id": seg["id"],
                "speaker": seg["speaker"],
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"],
                "overlap": seg["overlap"],
                "overlap_with": seg["overlap_with"],
                "partner_texts": " | ".join(partners),
                "turns": describe_turns(overlap_turns(seg, turns, min_sec)),
            }
        )
    return pd.DataFrame(rows)


def build_segments(words, regular, names, config):
    """Return segments with ids and overlap marks from words that have a speaker label and the regular turns."""
    words = remove_repeated_words(words, config.repeat_tolerance_sec)
    words = words.assign(speaker=words["speaker"].map(names))
    segments = number_segments(words_to_segments(words, config.segment_gap_sec))
    marked = mark_overlap(segments, name_turns(regular, names), config.overlap_min_sec)
    return number_overlaps(marked)


def short_value(value):
    """Write a value of a table field for a short example: long lists and texts are cut."""
    if isinstance(value, list) and len(value) > 3:
        return f"list of {len(value)}: {value[:3]} ..."
    text = str(value)
    return text if len(text) <= 60 else text[:57] + "..."


def table_structure(rows):
    """Describe a table of dict rows: every field with its type and an example from the first row."""
    first = rows[0]
    return pd.DataFrame(
        {
            "field": list(first),
            "type": [type(value).__name__ for value in first.values()],
            "example": [short_value(value) for value in first.values()],
        }
    )


def clean_segments(segments):
    """Return segments with keys in the agreed order and rounded times."""
    keys = ["id", "start", "end", "speaker", "text", "words", "overlap", "overlap_id", "overlap_with"]
    out = []
    for seg in segments:
        seg = dict(seg, start=round(seg["start"], 3), end=round(seg["end"], 3))
        out.append({key: seg[key] for key in keys})
    return out


def save_session(folder, name, segments, overlaps, speakers):
    """Save one session: <name>.json (segments), <name>_overlaps.json (one row per overlap) and <name>_speakers.json (one row per speaker, with the embedding)."""
    folder.mkdir(parents=True, exist_ok=True)
    tables = {"": segments, "_overlaps": overlaps, "_speakers": speakers}
    for suffix, rows in tables.items():
        (folder / f"{name}{suffix}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))


def read_rows(path):
    """Read a JSON table; a missing file (a session saved by an older version) gives an empty table."""
    return json.loads(path.read_text()) if path.exists() else []


def load_session(folder, name):
    """Load segments, the overlap table and the speaker table saved by save_session."""
    segments = json.loads((folder / f"{name}.json").read_text())
    overlaps = read_rows(folder / f"{name}_overlaps.json")
    speakers = read_rows(folder / f"{name}_speakers.json")
    return segments, overlaps, speakers


def segment_audio(signal, seg):
    """Cut the audio of one segment from the whole signal (for example for an emotion model)."""
    return signal[int(seg["start"] * sample_rate) : int(seg["end"] * sample_rate)]


class SessionPipeline:
    """Wav file in, diarization and word-level transcription out, as speaker_1, speaker_2, ... segments."""

    def __init__(self, config, token):
        self.config = config
        self.diarizer = load_pipeline(config.diar_model, token, config.device)
        self.faster = is_faster_whisper(config.session_whisper)
        if self.faster:
            self.whisper = load_faster_whisper(config.session_whisper, config.session_whisper_revision, config.device)
        else:
            self.whisper = load_whisper(config.session_whisper, config.device)

    def diarize(self, signal, num_speakers):
        """Return regular turns, exclusive turns, speaker labels and one embedding per label."""
        audio = {"waveform": torch.from_numpy(signal).float().unsqueeze(0), "sample_rate": sample_rate}
        output = self.diarizer(audio, num_speakers=num_speakers)
        torch.cuda.empty_cache()
        regular = to_table(output.speaker_diarization, "regular")
        exclusive = to_table(output.exclusive_speaker_diarization, "exclusive")
        return regular, exclusive, output.speaker_diarization.labels(), output.speaker_embeddings

    def transcribe(self, signal, language):
        """Return a table of words with start, end and text."""
        params = {**self.config.session_whisper_params, "language": language}
        if self.faster:
            return faster_words(self.whisper, signal, params)
        return transcribe_words(self.whisper, signal, sample_rate, params)

    def run_signal(self, signal, num_speakers, language, report=ignore_step):
        """Process one signal, return (segments, overlap table, speaker table); report(step) is called before each step."""
        report("diarization")
        regular, exclusive, labels, vectors = self.diarize(signal, num_speakers)
        names = speaker_names(labels)
        report("transcription")
        words = self.transcribe(signal, language)
        free_memory()
        words = assign_speakers(words, exclusive)
        report("segments")
        segments = build_segments(words, regular, names, self.config)
        overlaps = build_overlaps(segments, name_turns(regular, names), self.config.overlap_min_sec)
        return clean_segments(segments), overlaps, build_speakers(labels, names, vectors)

    def run_many(self, path, folder, num_speakers, language):
        """Process a wav file or every wav in a folder; files that are already done are skipped.

        num_speakers is a number for all files or a dict {file name: number}; language is e.g. "en" or "pl".
        """
        for wav in find_wavs(path):
            if (folder / f"{wav.stem}.json").exists():
                continue
            count = num_speakers[wav.name] if isinstance(num_speakers, dict) else num_speakers
            segments, overlaps, speakers = self.run_signal(load_wav(wav), count, language)
            save_session(folder, wav.stem, segments, overlaps, speakers)
