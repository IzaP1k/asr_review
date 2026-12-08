import os

import pandas as pd
from dotenv import load_dotenv

import config
from core import config as core_config
from core import model_compare as mc
from core.asr_pipeline import AsrPipeline, run_job
from core.session_pipeline import speaker_names

load_dotenv(config.env_file)


def base_pipeline(language):
    """Return the base pipeline: firstDIAR with the base Whisper model (settings from the config)."""
    return AsrPipeline(
        order=config.order,
        model=config.base_model,
        language=language,
        speakers=config.speakers,
        params=config.params,
        token=os.getenv("HF_TOKEN"),
    )


def compare_job(key, language, pieces):
    """Return the worker job of one compared model."""
    model = config.compare_models[key]
    job = {"engine": model["engine"], "model": model["model"], "params": {}, "pieces": pieces}
    return {**job, "language": language, "bf16": False}


def run_compare(clip, result, folder, key):
    """Transcribe the same pieces as the base run with one compared model, return its words."""
    pieces = mc.merge_turns(result.turns, core_config.segment_gap_sec)
    job = compare_job(key, clip["language"], pieces)
    output = run_job(job, clip["signal"], folder, key)
    return mc.worker_words(output)


def base_words(result):
    """Return the words of the base model as a table like worker_words (text, start, end, conf, speaker)."""
    words = result.words.rename(columns={"word": "text"})
    return words[["start", "end", "text", "conf", "speaker"]]


def run_clip(clip):
    """Run the base pipeline and the compared models on one clip; return the result and words per model."""
    pipe = base_pipeline(clip["language"])
    result = pipe.run(clip)
    result.meta["wav"] = str(clip["wav"])  # a result made on another computer keeps the path from there
    folder = pipe.folder(clip["name"])
    words = {config.base_model: base_words(result)}
    for key in config.compare_models:
        words[key] = run_compare(clip, result, folder, key)
    return result, words


def label_names(result):
    """Return the map from diarization labels to speaker names of the result."""
    return speaker_names(result.speakers["label"].tolist())


def segment_words(seg, words):
    """Return the words of one speaker whose middle lies inside the segment."""
    middles = (words["start"] + words["end"]) / 2
    inside = (middles >= seg["start"]) & (middles <= seg["end"])
    same = words["speaker"] == seg["speaker"]
    return words[inside & same]


def named_words(words, names):
    """Return the words with speaker names; base words already have them."""
    known = words["speaker"].isin(names.values())
    if known.all():
        return words
    return words.assign(speaker=words["speaker"].map(names))


def model_texts(result, words):
    """Return one row per segment with the text of every model."""
    names = label_names(result)
    rows = []
    for seg in result.segments:
        row = {"segment_id": seg["id"]}
        for key, table in words.items():
            found = segment_words(seg, named_words(table, names))
            row[key] = " ".join(found["text"])
        rows.append(row)
    return pd.DataFrame(rows)
