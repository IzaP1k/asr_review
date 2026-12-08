import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly

import config
from core.session_pipeline import sample_rate
from core.transcription import free_gpu
from review.spans import frame_times, mask_agreement, mask_spans, spans_mask, table_spans


def frame_db(signal):
    """Return the start times and the RMS level in dB of the frames of a signal."""
    size = int(config.frame_sec * sample_rate)
    count = len(signal) // size
    frames = signal[: count * size].reshape(count, size)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    return frame_times(count * config.frame_sec, config.frame_sec)[:count], 20 * np.log10(rms + 1e-10)


def mad(values):
    """Return the median absolute deviation."""
    return np.median(np.abs(values - np.median(values)))


def loud_moments(signal):
    """Return the spans louder than median + loud_k * MAD of the clip."""
    times, levels = frame_db(signal)
    limit = np.median(levels) + config.loud_k * mad(levels)
    return mask_spans(levels > limit, times, config.frame_sec)


def clipping_share(signal):
    """Return the share of samples at the clipping level."""
    return float((np.abs(signal) >= config.clip_level).mean())


def noise_floor(levels):
    """Return the level of the quietest frames (noise floor) in dB."""
    return np.percentile(levels, config.noise_pct)


def energy_mask(signal):
    """Return the speech frames found by an energy threshold above the noise floor."""
    times, levels = frame_db(signal)
    return times, levels > noise_floor(levels) + config.energy_margin_db


def silero_mask(signal, times):
    """Return the speech frames found by Silero VAD."""
    from silero_vad import get_speech_timestamps, load_silero_vad

    model = load_silero_vad()
    stamps = get_speech_timestamps(torch.from_numpy(signal), model, sampling_rate=sample_rate, return_seconds=True)
    spans = [(stamp["start"], stamp["end"]) for stamp in stamps]
    return spans_mask(spans, times, config.frame_sec)


def speech_methods(signal, words):
    """Return the frame masks of speech: energy, Silero VAD and the words of the transcript."""
    times, energy = energy_mask(signal)
    silero = silero_mask(signal, times)
    text = spans_mask(table_spans(words), times, config.frame_sec)
    return times, {"energy": energy, "silero": silero, "words": text}


def speech_comparison(masks):
    """Return for every VAD method: agreement with the words, text in silence and speech without text (s)."""
    rows = []
    for method in ["energy", "silero"]:
        speech = masks[method]
        words = masks["words"]
        row = {"method": method, **mask_agreement(speech, words)}
        row["text_in_silence_sec"] = round((words & ~speech).sum() * config.frame_sec, 2)
        row["speech_without_text_sec"] = round((speech & ~words).sum() * config.frame_sec, 2)
        rows.append(row)
    both = mask_agreement(masks["energy"], masks["silero"])
    rows.append({"method": "energy vs silero", **both})
    return pd.DataFrame(rows)


def silence_text_spans(times, masks):
    """Return the spans with words where Silero VAD finds no speech (possible hallucinations)."""
    return mask_spans(masks["words"] & ~masks["silero"], times, config.frame_sec)


def segment_snr(signal, segments):
    """Return the mean level of every segment above the noise floor of the clip (dB)."""
    times, levels = frame_db(signal)
    floor = noise_floor(levels)
    rows = []
    for seg in segments.itertuples():
        inside = (times >= seg.start) & (times < seg.end)
        snr = levels[inside].mean() - floor if inside.any() else np.nan
        rows.append({"segment_id": seg.segment_id, "snr_db": round(snr, 1)})
    return pd.DataFrame(rows)


def windows(signal, rate):
    """Return the signal cut into windows of event_window_sec."""
    size = int(config.event_window_sec * rate)
    count = max(len(signal) // size, 1)
    return [signal[index * size : (index + 1) * size] for index in range(count)]


def panns_scores(signal):
    """Return the AudioSet scores of the event labels per window from PANNs (Cnn14)."""
    from panns_inference import AudioTagging, labels

    model = AudioTagging(checkpoint_path=None, device="cuda")
    audio = resample_poly(signal, 2, 1).astype("float32")
    batch = np.stack(windows(audio, 2 * sample_rate))
    size = config.event_batch
    parts = [model.inference(batch[i : i + size])[0] for i in range(0, len(batch), size)]
    scores = np.concatenate(parts)
    free_gpu(model)
    return label_table(scores, list(labels))


def ast_scores(signal):
    """Return the AudioSet scores of the event labels per window from the AST model."""
    from transformers import ASTFeatureExtractor, ASTForAudioClassification

    extractor = ASTFeatureExtractor.from_pretrained(config.ast_model)
    model = ASTForAudioClassification.from_pretrained(config.ast_model).to("cuda").eval()
    pieces = windows(signal, sample_rate)
    size = config.event_batch
    parts = []
    for i in range(0, len(pieces), size):
        inputs = extractor(pieces[i : i + size], sampling_rate=sample_rate, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs.to("cuda")).logits
        parts.append(torch.sigmoid(logits).cpu().numpy())
    scores = np.concatenate(parts)
    names = [model.config.id2label[index] for index in range(len(model.config.id2label))]
    free_gpu(model)
    return label_table(scores, names)


def label_table(scores, names):
    """Return a table with the window start and the score of every event label."""
    table = pd.DataFrame(scores, columns=names)[config.event_labels]
    start = np.arange(len(table)) * config.event_window_sec
    return table.round(3).assign(start=start, end=start + config.event_window_sec)


def event_comparison(panns, ast):
    """Return per label how many windows each model marks and the share of windows where they agree."""
    rows = []
    for label in config.event_labels:
        first = panns[label] >= config.event_min_score
        second = ast[label] >= config.event_min_score
        counts = {"label": label, "panns": int(first.sum()), "ast": int(second.sum())}
        rows.append({**counts, **mask_agreement(first, second)})
    return pd.DataFrame(rows)


def event_spans(scores, method):
    """Return the windows where an event label passes event_min_score, one row per label."""
    rows = []
    for label in config.event_labels:
        found = scores[scores[label] >= config.event_min_score]
        for row in found.itertuples():
            rows.append({"start": row.start, "end": row.end, "label": label, "method": method})
    return pd.DataFrame(rows, columns=["start", "end", "label", "method"])
