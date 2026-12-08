import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
import soundfile as sf

from core import config
from core import model_compare as mc
from core.asr_variant_c import diarize_with
from core.session_pipeline import (
    build_overlaps,
    build_segments,
    build_speakers,
    clean_segments,
    load_part,
    name_turns,
    sample_rate,
    speaker_names,
)
from core.transcription import assign_speakers


def diarization_args(speakers):
    """Return the pipeline arguments: None = auto, a number, or a (min, max) pair."""
    if speakers is None:
        return {}
    if isinstance(speakers, int):
        return {"num_speakers": speakers}
    low, high = speakers
    return {"min_speakers": low, "max_speakers": high}


def whisper_params(params):
    """Return the Whisper parameters: None = defaults, a name from config.whisper_changes, or a dict."""
    if params is None:
        return {}
    if isinstance(params, str):
        return dict(config.whisper_changes[params])
    return dict(params)


def short_tag(value):
    """Return a short readable tag of a setting (used in the folder name)."""
    if value is None:
        return "auto"
    if isinstance(value, str):
        return value
    text = json.dumps(value, sort_keys=True)
    return hashlib.md5(text.encode()).hexdigest()[:6]


def speaker_stats(speakers, segments):
    """Return the speaker rows with the speech time, the number of segments and the number of words."""
    rows = []
    for row in speakers:
        own = [seg for seg in segments if seg["speaker"] == row["speaker"]]
        seconds = sum(seg["end"] - seg["start"] for seg in own)
        count = sum(len(seg["words"]) for seg in own)
        rows.append({**row, "speech_sec": round(seconds, 3), "n_segments": len(own), "n_words": count})
    return rows


def words_table(segments):
    """Return one row per word with the segment, speaker and overlap id of its segment."""
    rows = []
    for seg in segments:
        info = {"segment_id": seg["id"], "speaker": seg["speaker"], "overlap_id": seg["overlap_id"]}
        for word in seg["words"]:
            rows.append({**info, "word": word["w"], "start": word["start"], "end": word["end"], "conf": word["conf"]})
    return pd.DataFrame(rows, columns=["segment_id", "speaker", "overlap_id", "word", "start", "end", "conf"])


def run_job(job, signal, folder, out_name):
    """Run one ASR job in the environment of its engine on a temporary 16 kHz wav (deleted after); output is cached."""
    out_path = folder / f"{out_name}_raw.json"
    if out_path.exists():
        return mc.load_json(out_path)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        wav = Path(temp) / "clip.wav"
        sf.write(wav, signal, sample_rate)
        job_path = Path(temp) / "job.json"
        mc.save_json(job_path, {**job, "wav": str(wav)})
        python = str(config.asr_python[job["engine"]])
        command = [python, "-m", "core.asr_worker", str(job_path), str(out_path)]
        done = subprocess.run(command, check=False, cwd=config.root, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(done.stderr[-3000:])
    return mc.load_json(out_path)


class Result:
    """Tables of one processed recording: segments, overlaps, speakers with embeddings, turns."""

    def __init__(self, meta, segments, overlaps, speakers, turns):
        self.meta = meta
        self.segments = segments
        self.overlaps = pd.DataFrame(overlaps)
        self.speakers = pd.DataFrame(speakers)
        self.turns = turns

    @property
    def segments_table(self):
        """Return one row per segment (without words)."""
        table = pd.DataFrame(self.segments).drop(columns="words")
        table = table.rename(columns={"id": "segment_id"})
        table.insert(4, "sec", (table["end"] - table["start"]).round(3))
        return table.assign(n_words=[len(seg["words"]) for seg in self.segments])

    @property
    def words(self):
        """Return one row per word."""
        return words_table(self.segments)

    @property
    def embeddings(self):
        """Return the voice embedding of every speaker (one row per speaker)."""
        vectors = self.speakers["embedding"].tolist()
        return pd.DataFrame(vectors, index=self.speakers["speaker"])

    @property
    def signal(self):
        """Return the audio of the clip (mono, 16 kHz), read from the original file."""
        return load_part(self.meta["wav"], self.meta["clip_start"], self.meta["duration_sec"])

    def add_features(self, extract):
        """Join the features to the segment table.

        extract(signal, segments, turns) returns a table with the column segment_id (one row per segment).
        """
        features = extract(self.signal, self.segments, self.turns)
        return self.segments_table.merge(features, on="segment_id", how="left")


def save_result(folder, name, result):
    """Save the result in four files: <name>.json, _overlaps.json, _speakers.json and _turns.csv."""
    mc.save_json(folder / f"{name}.json", {**result.meta, "segments": result.segments})
    mc.save_json(folder / f"{name}_overlaps.json", result.overlaps.to_dict("records"))
    mc.save_json(folder / f"{name}_speakers.json", result.speakers.to_dict("records"))
    result.turns.to_csv(folder / f"{name}_turns.csv", index=False)


def load_result(folder, name):
    """Load a result saved by save_result."""
    session = mc.load_json(folder / f"{name}.json")
    segments = session.pop("segments")
    overlaps = mc.load_json(folder / f"{name}_overlaps.json")
    speakers = mc.load_json(folder / f"{name}_speakers.json")
    turns = pd.read_csv(folder / f"{name}_turns.csv")
    return Result(session, segments, overlaps, speakers, turns)


class AsrPipeline:
    """Wav in, tables out: Whisper (faster-whisper) and pyannote diarization.

    order: "firstDIAR" (diarization, then ASR on the turns) or "firstASR" (ASR on the whole file, then speakers).
    model: a key of config.whisper_names. speakers: None (auto), a number or (min, max).
    params: None (defaults), a name from config.whisper_changes or a dict of faster-whisper parameters.
    """

    def __init__(self, order=None, model=None, language=None, speakers=None, params=None, out=None, token=None):
        self.order = order or config.asr_default_order
        self.model = model or config.asr_default_model
        self.language = language or config.asr_language
        self.speakers = speakers
        self.params = params
        self.out = Path(out or config.asr_out)
        self.token = token or os.getenv("HF_TOKEN")
        self.check_options()

    def check_options(self):
        """Stop with a clear message when the order or the model is unknown."""
        if self.order not in config.asr_orders:
            raise ValueError(f"order must be one of {list(config.asr_orders)}, got {self.order!r}")
        if self.model not in config.whisper_names:
            raise ValueError(f"model must be one of {list(config.whisper_names)}, got {self.model!r}")
        whisper_params(self.params)

    @property
    def label(self):
        """Return the name of the run folder (every setting that changes the result is in it)."""
        parts = [self.model, self.order, self.language, short_tag(self.speakers), short_tag(self.params)]
        return "__".join(parts)

    def folder(self, name):
        """Return the folder of one recording and this setting."""
        return self.out / name / self.label

    def diarize(self, signal):
        """Return the regular and exclusive turns, the labels, the embeddings and the time and memory used."""
        began = mc.start_measure()
        regular, exclusive, labels, vectors = diarize_with(signal, self.token, diarization_args(self.speakers))
        return regular, exclusive, labels, vectors, mc.stop_measure(began)

    def pieces(self, regular, duration):
        """Return the audio pieces for Whisper: speaker turns or the whole file."""
        if config.asr_orders[self.order] == "A":
            return mc.merge_turns(regular, config.segment_gap_sec)
        return [{"start": 0.0, "end": duration}]

    def run_worker(self, signal, pieces, folder):
        """Run faster-whisper in its own environment and return its output (cached next to the result)."""
        job = {"engine": "whisper", "model": config.whisper_names[self.model], "language": self.language}
        job.update(params=whisper_params(self.params), pieces=pieces)
        return run_job(job, signal, folder, "whisper")


    def build(self, name, clip, duration, diar, output):
        """Return the Result from the diarization and the Whisper output."""
        regular, exclusive, labels, vectors, diar_resources = diar
        names = speaker_names(labels)
        words = mc.worker_words(output)
        if config.asr_orders[self.order] == "B":
            words = assign_speakers(words, exclusive)
        segments = build_segments(words, regular, names, config)
        turns = name_turns(regular, names)
        overlaps = build_overlaps(segments, turns, config.overlap_min_sec)
        segments = clean_segments(segments)
        speakers = speaker_stats(build_speakers(labels, names, vectors), segments)
        meta = self.meta(name, clip, duration)
        meta.update(mc.add_resources({}, output, diar_resources))
        return Result(meta, segments, overlaps, speakers, turns)

    def meta(self, name, clip, duration):
        """Return the description of the run saved in the session file."""
        return {
            "session_id": name,
            "wav": str(clip["wav"]),
            "clip_start": clip["start"],
            "language": self.language,
            "duration_sec": round(duration, 3),
            "order": self.order,
            "model": self.model,
            "params": whisper_params(self.params),
            "speakers_setting": self.speakers,
        }

    def run(self, clip):
        """Process one clip (name, wav, start, signal) and return the Result; a saved result is loaded instead."""
        name = clip["name"]
        folder = self.folder(name)
        if (folder / f"{name}.json").exists():
            return load_result(folder, name)
        signal = clip["signal"]
        duration = len(signal) / sample_rate
        diar = self.diarize(signal)
        output = self.run_worker(signal, self.pieces(diar[0], duration), folder)
        result = self.build(name, clip, duration, diar, output)
        save_result(folder, name, result)
        return result
