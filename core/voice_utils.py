import re

import numpy as np
import pandas as pd

from core.voice_analysis import voice_analysis_config as config


def load_audio(path):
    """Load a wav file as mono signal with the sampling rate from config."""
    import librosa

    return librosa.load(path, sr=config.sample_rate, mono=True)


def to_seconds(text):
    """Convert 'hh:mm:ss' to seconds."""
    hours, minutes, seconds = text.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds)


def video_id(url):
    """Return the YouTube video id from a link (watch?v=..., youtu.be/...), or the text itself."""
    found = re.search(r"(?:v=|youtu\.be/)([\w-]{11})", url)
    return found.group(1) if found else url.strip()


def find_transcript_id(csv_path, url):
    """Return transcript_id of the recording with this YouTube link in AnnoMI."""
    df = pd.read_csv(csv_path, usecols=["transcript_id", "video_url"])
    ids = df["video_url"].map(video_id)
    found = df.loc[ids == video_id(url), "transcript_id"].unique()
    if len(found) == 0:
        raise ValueError(f"Link not found in AnnoMI: {url}")
    return int(found[0])


def get_turns(csv_path, transcript_id, duration):
    """Return utterances of one recording: speaker, start, end, text. End is the start of the next one."""
    df = pd.read_csv(csv_path)
    df = df[df["transcript_id"] == transcript_id].sort_values("utterance_id")
    turns = pd.DataFrame(
        {
            "speaker": df["interlocutor"].values,
            "start": df["timestamp"].map(to_seconds).values,
            "text": df["utterance_text"].values,
        }
    )
    turns["end"] = turns["start"].shift(-1).fillna(duration)
    return turns


def trim_turns(turns, start, end):
    """Keep utterances between start and end (seconds), cut the edges and shift time so start is 0."""
    kept = turns[(turns["end"] > start) & (turns["start"] < end)].copy()
    kept["start"] = kept["start"].clip(lower=start)
    kept["end"] = kept["end"].clip(upper=end)
    kept[["start", "end"]] = kept[["start", "end"]] - start
    return kept.reset_index(drop=True)


def save_wav(path, signal, sr):
    """Save a signal as wav file."""
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, signal, sr)


def cut(signal, sr, start, end):
    """Return the part of the signal between start and end (seconds)."""
    return signal[int(start * sr) : int(end * sr)]


def speaker_signal(signal, sr, segments, speaker):
    """Join all segments of one speaker into one signal."""
    own = segments[segments["speaker"] == speaker]
    parts = [cut(signal, sr, s, e) for s, e in zip(own["start"], own["end"])]
    return np.concatenate(parts)


def opensmile_features(signal, sr):
    """Return eGeMAPS functionals (88 features) as one row."""
    import opensmile

    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )
    return smile.process_signal(signal, sr).iloc[0]


def praat_features(signal, sr):
    """Return pitch, jitter, shimmer and HNR computed by Praat."""
    import parselmouth
    from parselmouth.praat import call

    sound = parselmouth.Sound(signal.astype(float), sampling_frequency=sr)
    f0 = sound.to_pitch().selected_array["frequency"]
    f0 = f0[f0 > 0]
    points = call(sound, "To PointProcess (periodic, cc)", 75, 500)
    jitter = call(points, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    shimmer = call([sound, points], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    hnr = call(sound.to_harmonicity(), "Get mean", 0, 0)
    return pd.Series(
        {
            "f0_mean": f0.mean(),
            "f0_std": f0.std(),
            "f0_min": f0.min(),
            "f0_max": f0.max(),
            "jitter": jitter,
            "shimmer": shimmer,
            "hnr": hnr,
        }
    )


def pitch_track(signal, sr):
    """Return time and F0 (Hz) of voiced frames, empty for too short signals."""
    import parselmouth

    if len(signal) < config.min_pitch_sec * sr:
        return np.array([]), np.array([])
    sound = parselmouth.Sound(signal.astype(float), sampling_frequency=sr)
    pitch = sound.to_pitch()
    f0 = pitch.selected_array["frequency"]
    return pitch.xs()[f0 > 0], f0[f0 > 0]


def librosa_features(signal, sr):
    """Return simple energy and spectral features."""
    import librosa

    rms = librosa.feature.rms(y=signal)[0]
    mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=13)
    features = {
        "rms_mean": rms.mean(),
        "rms_std": rms.std(),
        "zcr_mean": librosa.feature.zero_crossing_rate(signal)[0].mean(),
        "centroid_mean": librosa.feature.spectral_centroid(y=signal, sr=sr)[0].mean(),
    }
    for i, value in enumerate(mfcc.mean(axis=1), start=1):
        features[f"mfcc{i}_mean"] = value
    return pd.Series(features)


def frame_db(signal, hop=160, frame=400):
    """Return loudness (dB) of short frames, relative to the loudest one."""
    starts = range(0, len(signal) - frame, hop)
    rms = np.array([np.sqrt(np.mean(signal[i : i + frame] ** 2)) for i in starts])
    return 20 * np.log10(rms / rms.max() + 1e-10)


def find_pauses(signal, sr, hop=160):
    """Return list of (start, end) in seconds for silences longer than min_pause."""
    silent = frame_db(signal, hop=hop) < -config.silence_db
    pauses = []
    start = None
    for i, is_silent in enumerate(silent):
        if is_silent and start is None:
            start = i
        if not is_silent and start is not None:
            pauses.append((start * hop / sr, i * hop / sr))
            start = None
    if start is not None:
        pauses.append((start * hop / sr, len(silent) * hop / sr))
    return [(s, e) for s, e in pauses if e - s >= config.min_pause]


def pause_features(signal, sr):
    """Return number, length and share of pauses in the signal."""
    pauses = find_pauses(signal, sr)
    lengths = np.array([e - s for s, e in pauses])
    total = len(signal) / sr
    return pd.Series(
        {
            "duration": total,
            "n_pauses": len(pauses),
            "pauses_per_min": 60 * len(pauses) / total,
            "pause_mean": lengths.mean() if len(lengths) else 0.0,
            "pause_max": lengths.max() if len(lengths) else 0.0,
            "silence_ratio": lengths.sum() / total,
        }
    )


def energy_over_time(signal, sr, step=1.0):
    """Return mean loudness (dB) in windows of `step` seconds."""
    size = int(step * sr)
    chunks = [signal[i : i + size] for i in range(0, len(signal) - size, size)]
    rms = np.array([np.sqrt(np.mean(c**2)) for c in chunks])
    return 20 * np.log10(rms + 1e-10)


def text_style(texts, duration):
    """Return speech rate and simple complexity measures from utterances."""
    words = " ".join(texts).lower().split()
    lengths = [len(t.split()) for t in texts]
    return pd.Series(
        {
            "n_words": len(words),
            "words_per_min": 60 * len(words) / duration,
            "words_per_utterance": np.mean(lengths),
            "unique_words_ratio": len(set(words)) / len(words),
            "mean_word_length": np.mean([len(w) for w in words]),
        }
    )


def turn_windows(turns):
    """Cut every utterance into windows for speaker embeddings, drop too short ones."""
    rows = []
    for _, turn in turns.iterrows():
        start = turn["start"]
        while start + config.min_window_sec <= turn["end"]:
            end = min(start + config.window_sec, turn["end"])
            rows.append({"speaker": turn["speaker"], "start": start, "end": end})
            start = end
    return pd.DataFrame(rows)


def speaker_embeddings(signal, sr, windows):
    """Return one ECAPA embedding (192 numbers) per window."""
    import torch
    from speechbrain.inference.speaker import EncoderClassifier

    model = EncoderClassifier.from_hparams(source=config.voice_embed_model)
    vectors = []
    for start, end in zip(windows["start"], windows["end"]):
        part = torch.tensor(cut(signal, sr, start, end)).unsqueeze(0)
        vectors.append(model.encode_batch(part).squeeze().detach().numpy())
    return np.array(vectors)


def diarize(signal, sr):
    """Run pyannote diarization on a signal (token HF_TOKEN from .env), return speaker, start, end."""
    import os

    import torch
    from dotenv import load_dotenv
    from pyannote.audio import Pipeline

    load_dotenv()
    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("Missing HF_TOKEN. Add HF_TOKEN=... to the .env file.")
    pipeline = Pipeline.from_pretrained(config.diarization_model, token=token)
    audio = {"waveform": torch.tensor(signal).unsqueeze(0), "sample_rate": sr}
    result = pipeline(audio)
    annotation = getattr(result, "speaker_diarization", result)
    rows = [
        {"speaker": speaker, "start": turn.start, "end": turn.end}
        for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]
    return pd.DataFrame(rows)


def overlap_matrix(diarization, turns):
    """Return seconds of overlap: diarized speakers (rows) vs transcript speakers (columns)."""
    table = pd.DataFrame(
        0.0,
        index=sorted(diarization["speaker"].unique()),
        columns=sorted(turns["speaker"].unique()),
    )
    for _, d in diarization.iterrows():
        for _, t in turns.iterrows():
            common = min(d["end"], t["end"]) - max(d["start"], t["start"])
            if common > 0:
                table.loc[d["speaker"], t["speaker"]] += common
    return table


def save_figure(fig, name):
    """Save a figure as PNG (300 dpi) and PDF in the voice output folder."""
    config.voice_out.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.voice_out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(config.voice_out / f"{name}.pdf", bbox_inches="tight")
