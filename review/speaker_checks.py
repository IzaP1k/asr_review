import numpy as np
import pandas as pd
import torch

import config
from core.session_pipeline import sample_rate
from core.transcription import free_gpu
from review.spans import frame_times, mask_agreement, mask_spans, spans_mask, table_spans


def osd_spans(signal, token):
    """Return the overlapped speech from the segmentation model: frames with at least two active speakers."""
    from pyannote.audio import Inference, Model
    from pyannote.audio.pipelines.utils.diarization import SpeakerDiarizationMixin

    model = Model.from_pretrained(config.speaker_models, subfolder="segmentation", token=token)
    inference = Inference(model, device=torch.device("cuda"))
    audio = {"waveform": torch.from_numpy(signal).float().unsqueeze(0), "sample_rate": sample_rate}
    scores = inference(audio)
    frames = model.receptive_field
    free_gpu(inference, model)
    scores.data = (scores.data > config.osd_threshold).astype(float)
    count = SpeakerDiarizationMixin.speaker_count(scores, frames)
    times = np.array([count.sliding_window[index].middle for index in range(len(count.data))])
    found = mask_spans(count.data[:, 0] >= 2, times - frames.step / 2, frames.step)
    return found[found["end"] - found["start"] >= config.osd_min_on].reset_index(drop=True)


def overlap_comparison(diar_overlaps, osd, duration):
    """Return the seconds of overlap from the diarization and from OSD, their common part and IoU."""
    times = frame_times(duration, config.frame_sec)
    diar_mask = spans_mask(table_spans(diar_overlaps), times, config.frame_sec)
    osd_mask = spans_mask(table_spans(osd), times, config.frame_sec)
    seconds = {
        "diarization_sec": round(diar_mask.sum() * config.frame_sec, 2),
        "osd_sec": round(osd_mask.sum() * config.frame_sec, 2),
        "common_sec": round((diar_mask & osd_mask).sum() * config.frame_sec, 2),
    }
    return {**seconds, **mask_agreement(diar_mask, osd_mask)}


def short_turns(turns):
    """Return the diarization turns shorter than short_turn_sec."""
    sec = turns["end"] - turns["start"]
    return turns.assign(sec=sec.round(3))[sec < config.short_turn_sec]


def ends_sentence(text):
    """Tell if a text ends with a sentence end mark."""
    return text.strip().endswith(config.sentence_end)


def mid_sentence_changes(segments):
    """Return the segments after which the speaker changes although the sentence is not finished."""
    ordered = segments.sort_values("start").reset_index(drop=True)
    rows = []
    for index in range(len(ordered) - 1):
        current = ordered.iloc[index]
        following = ordered.iloc[index + 1]
        other_speaker = following["speaker"] != current["speaker"]
        if other_speaker and not ends_sentence(current["text"]):
            rows.append({"segment_id": current["segment_id"], "next_id": following["segment_id"]})
    return pd.DataFrame(rows, columns=["segment_id", "next_id"])


def speaker_blocks(segments):
    """Return the blocks of one speaker not interrupted by anybody: time, segments in the block and gaps inside."""
    blocks = []
    for seg in segments.sort_values("start").itertuples():
        same = bool(blocks) and blocks[-1]["speaker"] == seg.speaker
        if same:
            blocks[-1]["gaps"].append(round(seg.start - blocks[-1]["end"], 3))
            blocks[-1]["end"] = max(blocks[-1]["end"], seg.end)
            blocks[-1]["n_segments"] += 1
        else:
            blocks.append({"speaker": seg.speaker, "start": seg.start, "end": seg.end, "n_segments": 1, "gaps": []})
    table = pd.DataFrame(blocks, columns=["speaker", "start", "end", "n_segments", "gaps"])
    return table.assign(sec=(table["end"] - table["start"]).round(3))


def block_summary(blocks):
    """Return the block statistics: length, how often a block is split without an interruption, the gaps."""
    gaps = [gap for block_gaps in blocks["gaps"] for gap in block_gaps]
    split = blocks["n_segments"] > 1
    return {
        "blocks": len(blocks),
        "block_sec_median": round(blocks["sec"].median(), 2),
        "block_sec_mean": round(blocks["sec"].mean(), 2),
        "split_blocks": int(split.sum()),
        "split_share": round(split.mean(), 3) if len(blocks) else np.nan,
        "gaps_inside": len(gaps),
        "gap_median_sec": round(float(np.median(gaps)), 2) if gaps else np.nan,
    }


def segment_embeddings(signal, segments, token):
    """Return the voice embedding of every segment of at least embedding_min_sec (pyannote)."""
    from pyannote.audio import Inference, Model

    model = Model.from_pretrained(config.speaker_models, subfolder="embedding", token=token)
    inference = Inference(model, window="whole", device=torch.device("cuda"))
    rows = {}
    for seg in segments.itertuples():
        if seg.end - seg.start < config.embedding_min_sec:
            continue
        part = signal[int(seg.start * sample_rate) : int(seg.end * sample_rate)]
        audio = {"waveform": torch.from_numpy(part).float().unsqueeze(0), "sample_rate": sample_rate}
        rows[seg.segment_id] = np.asarray(inference(audio)).ravel()
    free_gpu(inference, model)
    return rows


def cosine_distance(first, second):
    """Return the cosine distance of two vectors."""
    return 1 - np.dot(first, second) / (np.linalg.norm(first) * np.linalg.norm(second))


def speaker_consistency(segments, embeddings):
    """Return the cosine distance of every segment embedding to the mean embedding of its speaker."""
    known = segments[segments["segment_id"].isin(embeddings)]
    rows = []
    for speaker, own in known.groupby("speaker"):
        centroid = np.mean([embeddings[index] for index in own["segment_id"]], axis=0)
        for index in own["segment_id"]:
            distance = cosine_distance(embeddings[index], centroid)
            rows.append({"segment_id": index, "speaker": speaker, "distance": round(float(distance), 3)})
    table = pd.DataFrame(rows, columns=["segment_id", "speaker", "distance"])
    flag = table["distance"].gt(config.embedding_max_distance).map({True: "speaker_mismatch", False: ""})
    return table.assign(flag=flag)


def f0_jumps(features):
    """Return the segments whose mean F0 is far (semitones) from the median of their speaker."""
    median = features.groupby("speaker")["f0_mean"].transform("median")
    difference = features["f0_mean"] - median
    jump = difference.abs()
    side = difference.gt(0).map({True: "wyżej", False: "niżej"})
    details = [f"głos {where} niż zwykle o {value:.1f} półtonu" for where, value in zip(side, jump)]
    table = features[["segment_id", "speaker", "f0_mean"]].assign(f0_jump=jump.round(2), detail=details)
    return table[jump > config.f0_jump_semitones]
