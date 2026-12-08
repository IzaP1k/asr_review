import ctypes
import gc
import sys

import pandas as pd
import torch

from core.system_metrics import cache_path, save_table


def whisper_dtype(device):
    """Return fp16 on a GPU and fp32 on the CPU (fp16 is very slow there)."""
    if str(device).startswith("cuda"):
        return torch.float16
    return torch.float32


def load_whisper(model_id, device):
    """Load a Whisper model as a transformers pipeline on the device (fp16 on a GPU, fp32 on the CPU)."""
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    dtype = whisper_dtype(device)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, dtype=dtype, low_cpu_mem_usage=True, use_safetensors=True
    )
    model.to(device)
    processor = AutoProcessor.from_pretrained(model_id, clean_up_tokenization_spaces=True)
    return pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        dtype=dtype,
        device=device,
    )


def free_gpu(*objects):
    """Delete objects and release GPU memory."""
    for obj in objects:
        del obj
    gc.collect()
    torch.cuda.empty_cache()


def trim_memory():
    """Give freed RAM back to the system; works only on Linux, return True if it was done."""
    if not sys.platform.startswith("linux"):
        return False
    ctypes.CDLL("libc.so.6").malloc_trim(0)
    return True


def free_memory():
    """Release unused GPU memory and RAM."""
    free_gpu()
    trim_memory()


def transcribe(pipe, signal, rate, params):
    """Transcribe a long signal (sentence-level timestamps), return table with start, end and text."""
    kwargs = {key: value for key, value in params.items() if value is not None}
    kwargs["task"] = "transcribe"
    torch.manual_seed(42)
    result = pipe({"raw": signal, "sampling_rate": rate}, return_timestamps=True, generate_kwargs=kwargs)
    return chunks_to_table(result["chunks"], len(signal) / rate)


def chunks_to_table(chunks, duration):
    """Convert pipeline chunks to a table; a missing end time becomes the signal duration."""
    rows = []
    for chunk in chunks:
        start, end = chunk["timestamp"]
        rows.append({"start": start, "end": duration if end is None else end, "text": chunk["text"].strip()})
    return pd.DataFrame(rows, columns=["start", "end", "text"])


def assign_speakers(segments, turns):
    """Give each segment the speaker with most overlap in turns (nearest turn if none overlaps)."""
    labels = []
    for seg in segments.itertuples():
        overlap = (turns["end"].clip(upper=seg.end) - turns["start"].clip(lower=seg.start)).clip(lower=0)
        if overlap.sum() > 0:
            labels.append(overlap.groupby(turns["speaker"]).sum().idxmax())
        else:
            gap = (turns["start"] - seg.end).clip(lower=0) + (seg.start - turns["end"]).clip(lower=0)
            labels.append(turns["speaker"].iloc[gap.argmin()])
    return segments.assign(speaker=labels)


def is_repeat(word, kept, tolerance):
    """Tell if the word repeats the kept word: same speaker, same text, start and end within tolerance."""
    if kept is None:
        return False
    same_speaker = word.speaker == kept.speaker
    same_text = word.text == kept.text
    close_start = abs(word.start - kept.start) <= tolerance
    close_end = abs(word.end - kept.end) <= tolerance
    return same_speaker and same_text and close_start and close_end


def repeat_mask(words, tolerance):
    """Tell for each word if it repeats the last kept word (same speaker, same text, times within tolerance)."""
    mask = []
    kept = None
    for word in words.itertuples():
        repeated = is_repeat(word, kept, tolerance)
        mask.append(repeated)
        if not repeated:
            kept = word
    return mask


def remove_repeated_words(words, tolerance):
    """Keep one copy of a word that Whisper repeated with (almost) the same times for one speaker."""
    keep = [not repeated for repeated in repeat_mask(words, tolerance)]
    return words[keep].reset_index(drop=True)


def transcribe_meetings(model_id, settings, signals, config):
    """Transcribe every meeting with every setting; results are cached as CSV, the model loads only when needed."""
    folder = config.system_test
    folder.mkdir(parents=True, exist_ok=True)
    short = model_id.split("/")[-1]
    tables = {}
    pipe = None
    for setting, params in settings.items():
        for meeting, (signal, rate) in signals.items():
            path = cache_path(config, "whisper", short, setting, meeting)
            if not path.exists():
                if pipe is None:
                    pipe = load_whisper(model_id, config.device)
                save_table(transcribe(pipe, signal, rate, params), path)
            tables[(short, setting, meeting)] = pd.read_csv(path, keep_default_na=False)
    free_gpu(pipe)
    return tables


def transcribe_words(pipe, signal, rate, params):
    """Transcribe a long signal with word timestamps, return table with start, end and text per word."""
    kwargs = {key: value for key, value in params.items() if value is not None}
    kwargs["task"] = "transcribe"
    torch.manual_seed(42)
    result = pipe({"raw": signal, "sampling_rate": rate}, return_timestamps="word", generate_kwargs=kwargs)
    return chunks_to_table(result["chunks"], len(signal) / rate)


def is_faster_whisper(model_id):
    """Tell if the model is in the faster-whisper (CTranslate2) format."""
    return "faster-whisper" in model_id.lower()


def load_faster_whisper(model_id, revision, device):
    """Load a faster-whisper model (fp16 on a GPU, fp32 on the CPU)."""
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download

    folder = snapshot_download(model_id, revision=revision)
    compute_type = "float32"
    if str(device).startswith("cuda"):
        compute_type = "float16"
    return WhisperModel(folder, device=str(device), compute_type=compute_type)


def faster_words(model, signal, params):
    """Transcribe a 16 kHz signal with faster-whisper, return table with start, end and text per word."""
    kwargs = {key: value for key, value in params.items() if value is not None}
    if "num_beams" in kwargs:
        kwargs["beam_size"] = kwargs.pop("num_beams")
    segments, _ = model.transcribe(signal, task="transcribe", word_timestamps=True, **kwargs)
    rows = []
    for segment in segments:
        for word in segment.words or []:
            rows.append({"start": word.start, "end": word.end, "text": word.word.strip()})
    return pd.DataFrame(rows, columns=["start", "end", "text"])


def transcribe_regions(pipe, signal, rate, params, regions):
    """Transcribe only the given regions (start, end in seconds); word times are in the whole recording."""
    tables = []
    for region in regions.itertuples():
        part = signal[int(region.start * rate) : int(region.end * rate)]
        words = transcribe_words(pipe, part, rate, params)
        tables.append(words.assign(start=words["start"] + region.start, end=words["end"] + region.start))
    if not tables:
        return pd.DataFrame(columns=["start", "end", "text"])
    return pd.concat(tables, ignore_index=True)
