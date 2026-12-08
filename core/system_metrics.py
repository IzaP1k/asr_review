import jiwer
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def word_counts(ref, hyp):
    """Return reference words, hits and errors (substitutions + deletions + insertions) of two texts."""
    ref_words = ref.split()
    hyp_words = hyp.split()
    if not ref_words:
        return {"n_ref": 0, "hits": 0, "errors": len(hyp_words)}
    if not hyp_words:
        return {"n_ref": len(ref_words), "hits": 0, "errors": len(ref_words)}
    out = jiwer.process_words(ref, hyp)
    errors = out.substitutions + out.deletions + out.insertions
    return {"n_ref": len(ref_words), "hits": out.hits, "errors": errors}


def speaker_texts(table, column):
    """Join the text of every speaker in time order, return {speaker: text}."""
    ordered = table.sort_values("start")
    return {name: " ".join(part[column]) for name, part in ordered.groupby("speaker")}


def match_speakers(ref_texts, hyp_texts):
    """Match reference to hypothesis speakers with the fewest word errors (cpWER matching)."""
    refs = list(ref_texts)
    hyps = list(hyp_texts)
    size = max(len(refs), len(hyps))
    cost = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            ref = ref_texts[refs[i]] if i < len(refs) else ""
            hyp = hyp_texts[hyps[j]] if j < len(hyps) else ""
            cost[i, j] = word_counts(ref, hyp)["errors"]
    rows, cols = linear_sum_assignment(cost)
    return {refs[i]: hyps[j] for i, j in zip(rows, cols) if i < len(refs) and j < len(hyps)}


def speaker_errors(ref_texts, hyp_texts, mapping):
    """Return word counts per reference speaker plus extra hypothesis speakers (all insertions)."""
    rows = []
    for speaker, ref in ref_texts.items():
        hyp = hyp_texts.get(mapping.get(speaker), "")
        rows.append({"speaker": speaker, **word_counts(ref, hyp)})
    extra = set(hyp_texts) - set(mapping.values())
    for speaker in extra:
        rows.append({"speaker": f"extra_{speaker}", **word_counts("", hyp_texts[speaker])})
    return pd.DataFrame(rows)


def hypothesis_words(system):
    """Split system segments into words; word times are spread evenly over the segment."""
    rows = []
    for seg in system.itertuples():
        words = seg.norm.split()
        step = (seg.end - seg.start) / max(len(words), 1)
        for i, word in enumerate(words):
            rows.append({"time": seg.start + (i + 0.5) * step, "speaker": seg.speaker, "word": word})
    return pd.DataFrame(rows, columns=["time", "speaker", "word"])


def has_overlap(ref):
    """Flag reference utterances that overlap in time with an utterance of another speaker."""
    start = ref["start"].to_numpy()
    end = ref["end"].to_numpy()
    speaker = ref["speaker"].to_numpy()
    cross = (start[:, None] < end[None, :]) & (end[:, None] > start[None, :])
    other = speaker[:, None] != speaker[None, :]
    return (cross & other).any(axis=1)


def utterance_errors(ref, words, mapping):
    """Compare every reference utterance with the words of its matched speaker spoken in that time."""
    rows = []
    for utt in ref.itertuples():
        inside = words[(words["time"] >= utt.start) & (words["time"] < utt.end)]
        mine = inside[inside["speaker"] == mapping.get(utt.speaker)]
        hyp = " ".join(mine["word"])
        counts = word_counts(utt.norm, hyp)
        rows.append({"speaker": utt.speaker, "start": utt.start, "ref": utt.norm, "hyp": hyp, "overlap": utt.overlap, **counts})
    return pd.DataFrame(rows)


def evaluate_text(ref, system, normalize):
    """Return meeting, speaker and utterance error tables of one meeting.

    ref needs start, end, speaker, text; system needs start, end, speaker, text.
    """
    ref = ref.copy()
    ref["overlap"] = has_overlap(ref)
    ref["norm"] = ref["text"].map(normalize)
    ref = ref[ref["norm"] != ""]
    system = system.copy()
    system["norm"] = system["text"].map(normalize)
    system = system[system["norm"] != ""]

    ref_texts = speaker_texts(ref, "norm")
    hyp_texts = speaker_texts(system, "norm")
    mapping = match_speakers(ref_texts, hyp_texts)
    per_speaker = speaker_errors(ref_texts, hyp_texts, mapping)
    plain = word_counts(" ".join(ref.sort_values("start")["norm"]), " ".join(system.sort_values("start")["norm"]))
    total = per_speaker[["n_ref", "hits", "errors"]].sum()
    meeting = {
        "cpwer": total["errors"] / total["n_ref"],
        "wer": plain["errors"] / plain["n_ref"],
        "mer": plain["errors"] / (plain["hits"] + plain["errors"]),
        "n_ref": plain["n_ref"],
        "n_speakers_ref": len(ref_texts),
        "n_speakers_hyp": len(hyp_texts),
    }
    utterances = utterance_errors(ref, hypothesis_words(system), mapping)
    return meeting, per_speaker[~per_speaker["speaker"].str.startswith("extra_")], utterances


def summarize(table, by=None):
    """Pooled WER and MER (sum of errors over sum of words), mean semantic distance, per group."""
    if by is None:
        table = table.assign(all="all")
        by = "all"
    rows = []
    for name, part in table.groupby(by):
        row = {by: name, "n_ref": part["n_ref"].sum()}
        row["wer"] = part["errors"].sum() / part["n_ref"].sum()
        row["mer"] = part["errors"].sum() / (part["hits"].sum() + part["errors"].sum())
        if "semantic_wer" in part:
            row["semantic_wer"] = part["semantic_wer"].mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index(by)


def semantic_distance(model, refs, hyps):
    """Return 1 - cosine similarity of sentence embeddings; 1 when the hypothesis is empty."""
    ref_emb = model.encode(list(refs), normalize_embeddings=True)
    hyp_emb = model.encode(list(hyps), normalize_embeddings=True)
    distance = 1 - (ref_emb * hyp_emb).sum(axis=1)
    empty = np.array([text == "" for text in hyps])
    return np.where(empty, 1.0, distance)


def cache_path(config, *parts):
    """Return the checkpoint path for one result; the name includes the test length."""
    tag = f"{config.test_minutes}min" if config.test_minutes else "full"
    return config.system_test / f"{'_'.join(parts)}_{tag}.csv"


def save_table(table, path):
    """Save a table so that an interrupted run never leaves a broken file."""
    temp = path.with_suffix(".tmp")
    table.to_csv(temp, index=False)
    temp.replace(path)


def aligned_pairs(ref_words, hyp_words):
    """Return the reference and hypothesis speakers of every matched or substituted word pair.

    ref_words and hyp_words are tables with word and speaker, in time order.
    """
    rows = []
    if ref_words.empty or hyp_words.empty:
        return pd.DataFrame(rows, columns=["ref_speaker", "hyp_speaker"])
    out = jiwer.process_words(" ".join(ref_words["word"]), " ".join(hyp_words["word"]))
    ref_speakers = ref_words["speaker"].to_numpy()
    hyp_speakers = hyp_words["speaker"].to_numpy()
    for chunk in out.alignments[0]:
        if chunk.type not in ("equal", "substitute"):
            continue
        for offset in range(chunk.ref_end_idx - chunk.ref_start_idx):
            ref_speaker = ref_speakers[chunk.ref_start_idx + offset]
            hyp_speaker = hyp_speakers[chunk.hyp_start_idx + offset]
            rows.append({"ref_speaker": ref_speaker, "hyp_speaker": hyp_speaker})
    return pd.DataFrame(rows, columns=["ref_speaker", "hyp_speaker"])


def wder(pairs, mapping):
    """Return the word diarization error rate: share of aligned word pairs with a wrong speaker after mapping."""
    if pairs.empty:
        return np.nan
    expected = pairs["ref_speaker"].map(mapping)
    wrong = expected != pairs["hyp_speaker"]
    return float(wrong.mean())
