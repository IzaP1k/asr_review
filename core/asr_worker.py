import gc
import json
import re
import resource
import sys
import time
from pathlib import Path

import soundfile as sf
import torch

from core import config

rate = 16000


def cleanup(*objects):
    """Delete the objects and release the memory of the GPU."""
    for obj in objects:
        del obj
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


def cut_pieces(signal, pieces):
    """Return the audio of every piece (start and end in seconds)."""
    parts = []
    for piece in pieces:
        first = int(piece["start"] * rate)
        last = int(piece["end"] * rate)
        parts.append(signal[first:last])
    return parts


def shift_words(words, offset):
    """Return the words with times moved by offset seconds."""
    shifted = []
    for word in words:
        start = round(word["start"] + offset, 3)
        end = round(word["end"] + offset, 3)
        shifted.append(dict(word, start=start, end=end))
    return shifted


def whisper_words(parts, model_name, params, language):
    """Transcribe every part with faster-whisper, return a list of words per part."""
    from faster_whisper import WhisperModel

    model = WhisperModel(model_name, device="cuda", compute_type="float16")
    results = []
    for part in parts:
        segments, _ = model.transcribe(part, language=language, word_timestamps=True, **params)
        words = []
        for segment in segments:
            for word in segment.words or []:
                words.append({"w": word.word.strip(), "start": word.start, "end": word.end, "conf": word.probability})
        results.append(words)
    cleanup(model)
    return results


def nemo_word(stamp):
    """Return one NeMo word timestamp as a word entry."""
    return {"w": stamp["word"], "start": stamp["start"], "end": stamp["end"], "conf": None}


def load_nemo(model_name, bf16):
    """Load a NeMo model on the GPU; with bf16 the weights (not the preprocessor) are in bfloat16."""
    import nemo.collections.asr as nemo_asr

    model = nemo_asr.models.ASRModel.from_pretrained(model_name, map_location="cpu")
    if bf16:
        model = model.to(torch.bfloat16)
        model.preprocessor.float()
    return model.to("cuda").eval()


def nemo_words(parts, model_name, params, bf16):
    """Transcribe every part with a NeMo model, return a list of words per part."""
    model = load_nemo(model_name, bf16)
    results = []
    for part in parts:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            output = model.transcribe([part], timestamps=True, batch_size=1, verbose=False, **params)
        stamps = output[0].timestamp.get("word", [])
        results.append([nemo_word(stamp) for stamp in stamps])
    cleanup(model)
    return results


def qwen_texts(parts, max_new_tokens):
    """Transcribe every part with Qwen3-ASR, return the text of every part."""
    from qwen_asr import Qwen3ASRModel

    model = Qwen3ASRModel.from_pretrained(
        "Qwen/Qwen3-ASR-1.7B", dtype=torch.bfloat16, device_map="cuda", max_new_tokens=max_new_tokens
    )
    texts = []
    for part in parts:
        output = model.transcribe((part, rate), language=config.qwen_language)
        texts.append(output[0].text)
    cleanup(model)
    return texts


def word_targets(words, vocab):
    """Return the vocabulary ids of the letters of all words and the word index of every letter."""
    targets = []
    owners = []
    for index, word in enumerate(words):
        for letter in word.lower():
            if letter in vocab:
                targets.append(vocab[letter])
                owners.append(index)
    return targets, owners


def letter_spans(emission, targets, blank):
    """Return the first and last frame of every target letter (CTC forced alignment)."""
    import torchaudio.functional as audio_functional

    labels = torch.tensor([targets], dtype=torch.int32, device=emission.device)
    alignment, scores = audio_functional.forced_align(emission, labels, blank=blank)
    spans = audio_functional.merge_tokens(alignment[0], scores[0].exp())
    return [(span.start, span.end) for span in spans]


def word_times(words, owners, spans, frame_sec):
    """Return the words with start and end; a word without letters takes the end of the previous one."""
    entries = []
    previous_end = 0.0
    for index, word in enumerate(words):
        mine = [span for span, owner in zip(spans, owners) if owner == index]
        start = previous_end
        end = previous_end
        if mine:
            start = mine[0][0] * frame_sec
            end = mine[-1][1] * frame_sec
        entries.append({"w": word, "start": start, "end": end, "conf": None})
        previous_end = end
    return entries


def align_text(part, text, model, processor):
    """Return the words of the text with times found by wav2vec2 forced alignment."""
    words = text.split()
    vocab = processor.tokenizer.get_vocab()
    targets, owners = word_targets(words, vocab)
    if not targets:
        return []
    inputs = processor(part, sampling_rate=rate, return_tensors="pt").input_values.to("cuda")
    with torch.no_grad():
        emission = torch.log_softmax(model(inputs).logits, dim=-1)
    if emission.shape[1] < len(targets):
        return []
    spans = letter_spans(emission, targets, processor.tokenizer.pad_token_id)
    frame_sec = len(part) / rate / emission.shape[1]
    return word_times(words, owners, spans, frame_sec)


def qwen_words(parts, max_new_tokens):
    """Transcribe every part with Qwen3-ASR and align the words with wav2vec2."""
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    texts = qwen_texts(parts, max_new_tokens)
    processor = Wav2Vec2Processor.from_pretrained(config.wav2vec2_pl)
    model = Wav2Vec2ForCTC.from_pretrained(config.wav2vec2_pl).to("cuda").eval()
    results = []
    for part, text in zip(parts, texts):
        results.append(align_text(part, text, model, processor))
    cleanup(model)
    return results, texts


def transcribe_parts(job, parts):
    """Run the engine of the job on the parts, return words per part and raw texts (Qwen only)."""
    engine = job["engine"]
    if engine == "whisper":
        language = job.get("language", config.asr_language)
        return whisper_words(parts, job["model"], job["params"], language), None
    if engine == "nemo":
        return nemo_words(parts, job["model"], job["params"], job.get("bf16", False)), None
    return qwen_words(parts, job["params"]["max_new_tokens"])


def transcribe_long_parts(job, parts):
    """Transcribe only the parts of at least min_piece_sec; shorter parts get no words."""
    long_enough = [len(part) >= config.min_piece_sec * rate for part in parts]
    kept = [part for part, keep in zip(parts, long_enough) if keep]
    kept_words, kept_texts = transcribe_parts(job, kept)
    words = iter(kept_words)
    texts = iter(kept_texts or [])
    all_words = []
    all_texts = []
    for keep in long_enough:
        all_words.append(next(words) if keep else [])
        all_texts.append(next(texts, "") if keep else "")
    return all_words, all_texts


def ram_peak_mb():
    """Return the peak memory (RSS) of this process in MB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def run_job(job):
    """Transcribe the pieces of one job, return the words (times in the fragment) and the resources used."""
    signal, _ = sf.read(job["wav"], dtype="float32")
    parts = cut_pieces(signal, job["pieces"])
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    began = time.perf_counter()
    words, texts = transcribe_long_parts(job, parts)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - began
    pieces = []
    for piece, piece_words in zip(job["pieces"], words):
        pieces.append(dict(piece, words=shift_words(piece_words, piece["start"])))
    return {
        "pieces": pieces,
        "texts": texts,
        "time_s": round(seconds, 2),
        "vram_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "ram_peak_mb": round(ram_peak_mb(), 1),
    }


def clean_word(text):
    """Return the word without spaces around it (empty words are dropped later)."""
    return re.sub(r"\s+", " ", text).strip()


def main(job_path, out_path):
    """Read a job file, run it and save the output file (written in one step)."""
    job = json.loads(Path(job_path).read_text())
    result = run_job(job)
    for piece in result["pieces"]:
        piece["words"] = [dict(word, w=clean_word(word["w"])) for word in piece["words"] if clean_word(word["w"])]
    temp = Path(out_path).with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, default=float))
    temp.replace(out_path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
