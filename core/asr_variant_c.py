import pandas as pd
import torch

from core import config
from core.diarization import load_pipeline, to_table
from core.session_pipeline import (
    build_overlaps,
    build_segments,
    build_speakers,
    clean_segments,
    load_session,
    load_wav,
    name_turns,
    sample_rate,
    save_session,
    speaker_names,
)
from core.speech_regions import pad_and_merge, turn_regions
from core.transcription import (
    assign_speakers,
    free_gpu,
    load_whisper,
    transcribe_regions,
)


def diarize_with(signal, token, call_args):
    """Diarize with the given pipeline arguments (num_speakers or min_speakers and max_speakers; empty = auto)."""
    diarizer = load_pipeline(config.diar_model, token, config.device)
    audio = {"waveform": torch.from_numpy(signal).float().unsqueeze(0), "sample_rate": sample_rate}
    output = diarizer(audio, **call_args)
    regular = to_table(output.speaker_diarization, "regular")
    exclusive = to_table(output.exclusive_speaker_diarization, "exclusive")
    labels = output.speaker_diarization.labels()
    vectors = output.speaker_embeddings
    free_gpu(diarizer)
    return regular, exclusive, labels, vectors


def diarize_signal(signal, num_speakers, token):
    """Return regular turns, exclusive turns, speaker labels and one embedding per label."""
    return diarize_with(signal, token, {"num_speakers": num_speakers})


def transcribe_turns(signal, regular, language):
    """Return the words of the speech inside the diarization turns (variant C), with start, end and text."""
    duration = len(signal) / sample_rate
    regions = pad_and_merge(turn_regions(regular), duration, config.vad_pad_sec, config.vad_merge_gap_sec)
    whisper = load_whisper(config.session_whisper, config.device)
    params = {**config.session_whisper_params, "language": language}
    words = transcribe_regions(whisper, signal, sample_rate, params, regions)
    free_gpu(whisper)
    return words


def run_asr_variant_c(wav_path, num_speakers, language, token):
    """Return (segments, overlaps, speakers, turns): diarization, then Whisper on the turns only."""
    signal = load_wav(wav_path)
    regular, exclusive, labels, vectors = diarize_signal(signal, num_speakers, token)
    names = speaker_names(labels)
    words = assign_speakers(transcribe_turns(signal, regular, language), exclusive)
    segments = build_segments(words, regular, names, config)
    turns = name_turns(regular, names)
    overlaps = build_overlaps(segments, turns, config.overlap_min_sec)
    return clean_segments(segments), overlaps, build_speakers(labels, names, vectors), turns


def save_variant_c(name, segments, overlaps, speakers, turns):
    """Save the session and the turns in the folder of variant C."""
    save_session(config.sessions_c_out, name, segments, overlaps, speakers)
    turns.to_csv(config.sessions_c_out / f"{name}_turns.csv", index=False)


def load_variant_c(name):
    """Load (segments, overlaps, speakers, turns) saved for variant C."""
    segments, overlaps, speakers = load_session(config.sessions_c_out, name)
    turns = pd.read_csv(config.sessions_c_out / f"{name}_turns.csv")
    return segments, overlaps, speakers, turns


def get_variant_c(wav_path, num_speakers, language, token):
    """Load the saved result of variant C, or run the ASR and save it when it does not exist yet."""
    name = wav_path.stem
    if (config.sessions_c_out / f"{name}.json").exists():
        return load_variant_c(name)
    result = run_asr_variant_c(wav_path, num_speakers, language, token)
    save_variant_c(name, *result)
    return result
