import json
import subprocess
import time
from itertools import pairwise

import numpy as np
import pandas as pd
import psutil
import soundfile as sf
import torch

from core import config
from core.asr_variant_c import diarize_signal
from core.locgov_fragments import reference_for
from core.session_pipeline import (
    build_overlaps,
    build_segments,
    clean_segments,
    load_wav,
    mark_overlap,
    name_turns,
    number_overlaps,
    sample_rate,
    speaker_names,
)
from core.speech_regions import pad_and_merge, silero_regions
from core.transcription import assign_speakers


def run_entry(engine, model, params, model_label, change):
    """Return the description of one ASR run."""
    return {"engine": engine, "model": model, "params": params, "model_label": model_label, "change": change}


def build_runs():
    """Return every ASR run: defaults of all models and one changed parameter at a time (Whisper large-v3, Qwen)."""
    runs = {}
    for name, model in config.whisper_names.items():
        runs[name] = run_entry("whisper", model, {}, name, "default")
    for change, params in config.whisper_changes.items():
        model = config.whisper_names["whisper_large_v3"]
        runs[f"whisper_large_v3__{change}"] = run_entry("whisper", model, params, "whisper_large_v3", change)
    for name, entry in config.nemo_models.items():
        runs[name] = run_entry("nemo", entry["model"], entry["params"], name, "default")
        runs[name]["bf16"] = entry["bf16"]
    for tokens in config.qwen_tokens:
        params = {"max_new_tokens": tokens}
        if tokens == config.qwen_default_tokens:
            runs["qwen3_asr"] = run_entry("qwen", "Qwen/Qwen3-ASR-1.7B", params, "qwen3_asr", "default")
        else:
            change = f"tokens_{tokens}"
            runs[f"qwen3_asr__{change}"] = run_entry("qwen", "Qwen/Qwen3-ASR-1.7B", params, "qwen3_asr", change)
    return runs


def download_models(runs):
    """Download every model before the runs, so that the measured time does not include the download."""
    from huggingface_hub import snapshot_download

    repos = {config.wav2vec2_pl}
    for run in runs.values():
        repos.add(run["model"])
    for repo in sorted(repos):
        snapshot_download(repo)


def prepare_env(engine):
    """Create the environment of one ASR engine (Python 3.12, torch cu128, its requirements file) when missing."""
    python = config.asr_python[engine]
    if python.exists():
        return "ready"
    folder = python.parents[1]
    torch_install = ["uv", "pip", "install", "--python", str(python), *config.asr_env_torch]
    commands = [
        ["uv", "venv", "--python", config.asr_env_python, str(folder)],
        [*torch_install, "--index-url", config.asr_env_index],
        ["uv", "pip", "install", "--python", str(python), "-r", str(config.root / f"requirements-{engine}.txt")],
    ]
    for command in commands:
        subprocess.run(command, check=True, cwd=config.root)
    return "created"


def wav_path(name):
    """Return the wav file of a whole recording."""
    return config.locgov_audio / f"{name}.wav"


def fragment_duration(name):
    """Return the length of a fragment in seconds."""
    return sf.info(wav_path(name)).duration


def fragment_span(name):
    """Return the start and end of the whole recording."""
    return 0, fragment_duration(name)


def result_path(name, run_name):
    """Return the result file of one run on one fragment."""
    return config.model_compare_out / "results" / name / f"{run_name}.json"


def save_json(path, data):
    """Save data as JSON in one step (an interrupted run never leaves a broken file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=float))
    temp.replace(path)


def load_json(path):
    """Read a JSON file."""
    return json.loads(path.read_text())


def session_json(name, duration, speakers, segments, overlaps):
    """Return a session in the common format of the reference and the results."""
    return {
        "session_id": name,
        "language": config.asr_language,
        "duration_sec": round(duration, 3),
        "speakers": speakers,
        "segments": segments,
        "overlaps": overlaps,
    }


def spread_words(text, start, end):
    """Return the words of a text with times spread evenly over the utterance."""
    words = text.split()
    step = (end - start) / max(len(words), 1)
    entries = []
    for index, word in enumerate(words):
        first = round(start + index * step, 3)
        entries.append({"w": word, "start": first, "end": round(first + step, 3), "conf": None})
    return entries


def reference_segments(utterances):
    """Return the reference utterances as numbered segments with words."""
    segments = []
    for index, utterance in enumerate(utterances):
        words = spread_words(utterance["text"], utterance["start"], utterance["end"])
        segments.append({"id": index, **utterance, "words": words})
    return segments


def build_reference(utterances, name):
    """Return the reference of one fragment in the common format (times from the fragment start)."""
    start, end = fragment_span(name)
    found = reference_for(utterances, start, end)
    segments = reference_segments(found["utterances"])
    turns = pd.DataFrame(found["utterances"])
    marked = number_overlaps(mark_overlap(segments, turns, config.overlap_min_sec))
    overlaps = build_overlaps(marked, turns, config.overlap_min_sec)
    speakers = [{"speaker": speaker, "label": speaker} for speaker in found["speakers"]]
    return session_json(name, fragment_duration(name), speakers, clean_segments(marked), overlaps)


def start_measure():
    """Reset the GPU memory peak and return the start time."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return time.perf_counter()


def stop_measure(began):
    """Return time, peak GPU memory and RAM used since start_measure."""
    torch.cuda.synchronize()
    return {
        "time_s": round(time.perf_counter() - began, 2),
        "vram_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "ram_peak_mb": round(psutil.Process().memory_info().rss / 2**20, 1),
    }


def diar_path(name):
    """Return the cached diarization turns of a fragment."""
    return config.model_compare_out / "diar" / f"{name}.csv"


def diarize_fragment(name, num_speakers, token):
    """Diarize a fragment once with the given number of speakers; turns and resources are cached."""
    path = diar_path(name)
    if path.exists():
        return
    signal = load_wav(wav_path(name))
    began = start_measure()
    regular, exclusive, _, _ = diarize_signal(signal, num_speakers, token)
    resources = stop_measure(began)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([regular, exclusive], ignore_index=True).to_csv(path, index=False)
    save_json(path.with_suffix(".json"), resources)


def load_turns(name):
    """Return the regular (with overlap) and exclusive diarization turns of a fragment."""
    turns = pd.read_csv(diar_path(name))
    regular = turns[turns["kind"] == "regular"].reset_index(drop=True)
    exclusive = turns[turns["kind"] == "exclusive"].reset_index(drop=True)
    return regular, exclusive


def merge_turns(turns, max_gap):
    """Join consecutive turns of the same speaker closer than max_gap seconds, return pieces."""
    pieces = []
    for row in turns.sort_values("start").itertuples():
        same = bool(pieces) and pieces[-1]["speaker"] == row.speaker
        close = bool(pieces) and row.start - pieces[-1]["end"] <= max_gap
        if same and close:
            pieces[-1]["end"] = max(pieces[-1]["end"], float(row.end))
        else:
            pieces.append({"start": float(row.start), "end": float(row.end), "speaker": row.speaker})
    return pieces


def split_piece(piece, max_sec):
    """Split a piece longer than max_sec into equal parts."""
    count = max(int(np.ceil((piece["end"] - piece["start"]) / max_sec)), 1)
    edges = np.linspace(piece["start"], piece["end"], count + 1)
    return [dict(piece, start=float(first), end=float(last)) for first, last in pairwise(edges)]


def split_all(pieces, max_sec):
    """Split every piece longer than max_sec."""
    parts = []
    for piece in pieces:
        parts.extend(split_piece(piece, max_sec))
    return parts


def join_regions(regions, max_sec):
    """Join speech regions into pieces of at most max_sec seconds (a longer region stays alone)."""
    pieces = []
    for row in regions.itertuples():
        fits = bool(pieces) and row.end - pieces[-1]["start"] <= max_sec
        if fits:
            pieces[-1]["end"] = float(row.end)
        else:
            pieces.append({"start": float(row.start), "end": float(row.end)})
    return pieces


def speech_pieces(name, max_sec):
    """Return pieces of at most max_sec seconds cut in the pauses found by Silero VAD."""
    signal = load_wav(wav_path(name))
    duration = len(signal) / sample_rate
    regions = pad_and_merge(silero_regions(signal, sample_rate), duration, config.vad_pad_sec, 0.0)
    return split_all(join_regions(regions, max_sec), max_sec)


def variant_pieces(variant, engine, name, regular):
    """Return the audio pieces of a run: speaker turns (A) or the whole fragment (B); NeMo and Qwen get short pieces."""
    long_audio = engine == "whisper"
    if variant == "A":
        turns = merge_turns(regular, config.segment_gap_sec)
        if long_audio:
            return turns
        return split_all(turns, config.asr_chunk_sec)
    if long_audio:
        return [{"start": 0.0, "end": fragment_duration(name)}]
    return speech_pieces(name, config.asr_chunk_sec)


def run_worker(run, pieces, name, run_name):
    """Run the ASR worker in its own process and environment, return its output (cached)."""
    folder = config.model_compare_out / "raw" / name
    out_path = folder / f"{run_name}.json"
    if out_path.exists():
        return load_json(out_path)
    job_path = folder / f"{run_name}.job.json"
    job = {"engine": run["engine"], "model": run["model"], "params": run["params"], "wav": str(wav_path(name))}
    job["bf16"] = run.get("bf16", False)
    save_json(job_path, {**job, "pieces": pieces})
    python = str(config.asr_python[run["engine"]])
    command = [python, "-m", "core.asr_worker", str(job_path), str(out_path)]
    done = subprocess.run(command, check=False, cwd=config.root, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(done.stderr[-3000:])
    return load_json(out_path)


def worker_words(output):
    """Return the words of the worker output as a table (start, end, text, conf, speaker of the piece)."""
    rows = []
    for piece in output["pieces"]:
        for word in piece["words"]:
            entry = {"start": word["start"], "end": word["end"], "text": word["w"], "conf": word["conf"]}
            rows.append({**entry, "speaker": piece.get("speaker")})
    table = pd.DataFrame(rows, columns=["start", "end", "text", "conf", "speaker"])
    return table.sort_values("start", kind="stable").reset_index(drop=True)


def result_session(words, regular, name):
    """Return the result of a run in the common format: segments, overlaps from the diarization, speakers."""
    labels = sorted(regular["speaker"].unique())
    names = speaker_names(labels)
    segments = build_segments(words, regular, names, config)
    overlaps = build_overlaps(segments, name_turns(regular, names), config.overlap_min_sec)
    speakers = [{"speaker": names[label], "label": label} for label in labels]
    return session_json(name, fragment_duration(name), speakers, clean_segments(segments), overlaps)


def add_resources(session, asr, diar):
    """Return the session with the time and memory of the whole run (diarization + ASR)."""
    return {
        **session,
        "time_s": round(asr["time_s"] + diar["time_s"], 2),
        "asr_time_s": asr["time_s"],
        "diar_time_s": diar["time_s"],
        "vram_peak_mb": max(asr["vram_peak_mb"], diar["vram_peak_mb"]),
        "ram_peak_mb": max(asr["ram_peak_mb"], diar["ram_peak_mb"]),
    }


def run_one(name, run_name, run, variant):
    """Run one ASR setting in one pipeline variant on one fragment and save the result (skipped when saved)."""
    full_name = f"{variant}__{run_name}"
    path = result_path(name, full_name)
    if path.exists():
        return "saved before"
    regular, exclusive = load_turns(name)
    pieces = variant_pieces(variant, run["engine"], name, regular)
    output = run_worker(run, pieces, name, full_name)
    words = worker_words(output)
    if variant == "B":
        words = assign_speakers(words, exclusive)
    session = result_session(words, regular, name)
    session = add_resources(session, output, load_json(diar_path(name).with_suffix(".json")))
    session["run"] = {**run, "name": run_name, "variant": variant, "pieces": len(pieces)}
    save_json(path, session)
    return "done"


def run_variant(names, runs, variant):
    """Run every setting on every fragment in one variant; a failed run is reported and skipped."""
    rows = []
    for name in names:
        for run_name, run in runs.items():
            began = time.perf_counter()
            try:
                status = run_one(name, run_name, run, variant)
            except (RuntimeError, ValueError, KeyError, IndexError, OSError) as error:
                status = f"error: {str(error).strip().splitlines()[-1][:200]}"
            seconds = round(time.perf_counter() - began, 1)
            print(f"{variant} {name} {run_name}: {status} ({seconds} s)")
            rows.append({"fragment": name, "run": run_name, "variant": variant, "status": status})
    return pd.DataFrame(rows)


def load_results(names, variant=None):
    """Return {(fragment, variant__run): session} of all saved results (optionally of one variant)."""
    results = {}
    pattern = "*__*.json"
    if variant:
        pattern = f"{variant}__*.json"
    for name in names:
        for path in sorted((config.model_compare_out / "results" / name).glob(pattern)):
            results[(name, path.stem)] = load_json(path)
    return results
