import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf

from core import config
from core.locgov_audio import find_runs, read_segment, reference_mask, window_energy


def merge_blocks(utterances):
    """Return time blocks of the reference; overlapping utterances form one block."""
    blocks = []
    for row in utterances.sort_values("start").itertuples():
        if blocks and row.start < blocks[-1][1]:
            blocks[-1][1] = max(blocks[-1][1], row.end)
        else:
            blocks.append([row.start, row.end])
    return pd.DataFrame(blocks, columns=["start", "end"])


def snap_fragment(blocks, start):
    """Return (start, end) of the whole blocks that fit in the fragment length, or None."""
    limit = start + config.locgov_fragment_seconds
    inside = blocks[(blocks["start"] >= start) & (blocks["end"] <= limit)]
    if inside.empty:
        return None
    return inside["start"].min(), inside["end"].max()


def longest_pause(part):
    """Return length (seconds) of the longest run without reference speech."""
    runs = find_runs(~part)
    lengths = [last - first for first, last in runs]
    return max(lengths, default=0) * config.locgov_window


def utterances_in(utterances, start, end):
    """Return the utterances that lie inside the time span (utterances with end not after start are skipped)."""
    timed = utterances[utterances["end"] > utterances["start"]]
    inside = (timed["start"] >= start) & (timed["end"] <= end)
    return timed[inside]


def fragment_row(energy, mask, utterances, start, end):
    """Return loudness, speech share, speakers and the longest inner pause of one fragment."""
    window = config.locgov_window
    edge = int(config.locgov_edge_seconds / window)
    part = mask[int(start / window) : int(end / window)]
    energy_part = energy[int(start / window) : int(end / window)]
    return {
        "start": start,
        "end": end,
        "seconds": end - start,
        "db": energy_part.mean(),
        "speech_pct": 100 * part.mean(),
        "speakers": utterances_in(utterances, start, end)["speaker"].nunique(),
        "edges_speech": part[:edge].all() and part[-edge:].all(),
        "pause": longest_pause(part[edge:-edge]),
    }


def fragment_table(energy, mask, utterances):
    """Return one row for every candidate fragment cut at utterance blocks."""
    blocks = merge_blocks(utterances)
    rows = []
    for start in np.arange(0, len(mask) * config.locgov_window, config.locgov_fragment_step):
        span = snap_fragment(blocks, start)
        if span:
            rows.append(fragment_row(energy, mask, utterances, *span))
    return pd.DataFrame(rows).drop_duplicates(["start", "end"])


def remove_overlapping(table, chosen):
    """Return the rows that do not overlap in time with any chosen fragment."""
    for row in chosen:
        free = (table["end"] <= row["start"]) | (table["start"] >= row["end"])
        table = table[free]
    return table


def pick_fragments(table):
    """Return quietest, loudest and speech-pause-speech fragments that do not overlap (quietest first)."""
    long_enough = table["seconds"] >= config.locgov_min_fragment_seconds
    enough_speakers = table["speakers"] >= config.locgov_min_speakers
    valid = table[long_enough & enough_speakers]
    speech = valid[valid["speech_pct"] >= config.locgov_min_speech_pct]
    with_pause = valid[valid["edges_speech"] & (valid["pause"] >= config.locgov_min_pause)]
    chosen = {}
    chosen["quiet"] = speech.loc[speech["db"].idxmin()]
    free = remove_overlapping(speech, chosen.values())
    chosen["loud"] = free.loc[free["db"].idxmax()]
    free = remove_overlapping(with_pause, chosen.values())
    chosen["pause"] = free.loc[free["pause"].idxmax()]
    return pd.DataFrame(chosen).T.loc[["loud", "quiet", "pause"]]


def reference_for(utterances, start, end):
    """Return the reference of a fragment: speakers, whole utterances (times from 0) and full text."""
    inside = utterances_in(utterances, start, end).sort_values("start")
    shifted = inside.assign(start=inside["start"] - start, end=inside["end"] - start)
    return {
        "speakers": sorted(inside["speaker"].unique()),
        "n_speakers": int(inside["speaker"].nunique()),
        "text": " ".join(inside["text"]),
        "utterances": shifted[["speaker", "start", "end", "text"]].round(3).to_dict("records"),
    }


def save_fragments(path, fragments, utterances):
    """Cut the fragments to wav files and save the reference of each one next to it."""
    config.locgov_fragments.mkdir(parents=True, exist_ok=True)
    for kind, row in fragments.iterrows():
        name = f"{path.stem}_{kind}"
        samples, rate = read_segment(path, row["start"], row["end"])
        sf.write(config.locgov_fragments / f"{name}.wav", samples, rate)
        reference = {"session_id": name, "source": path.stem, "source_start": row["start"], "source_end": row["end"]}
        reference.update(reference_for(utterances, row["start"], row["end"]))
        text = json.dumps(reference, ensure_ascii=False, indent=1)
        (config.locgov_fragments / f"{name}_reference.json").write_text(text)


def plot_fragments(energy, fragments):
    """Plot energy of the recording and mark the chosen fragments."""
    time = np.arange(len(energy)) * config.locgov_window / 60
    _, ax = plt.subplots(figsize=(12, 3))
    ax.plot(time, energy, linewidth=0.5)
    colors = {"loud": "tab:red", "quiet": "tab:blue", "pause": "tab:green"}
    names = {"loud": "Najgłośniejszy", "quiet": "Najcichszy", "pause": "Mowa, przerwa, mowa"}
    for kind, row in fragments.iterrows():
        ax.axvspan(row["start"] / 60, row["end"] / 60, color=colors[kind], alpha=0.4, label=names[kind])
    ax.set_xlabel("Czas [min]")
    ax.set_ylabel("Energia [dB]")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, frameon=False)
    plt.show()


def find_fragments(path, utterances):
    """Pick three fragments with 2+ speakers, save audio and reference, plot them."""
    energy = window_energy(path, config.locgov_window)
    mask = reference_mask(utterances, len(energy), config.locgov_window)
    fragments = pick_fragments(fragment_table(energy, mask, utterances))
    save_fragments(path, fragments, utterances)
    plot_fragments(energy, fragments)
    return fragments[["start", "end", "seconds", "db", "speech_pct", "speakers", "pause"]].round(1)


def cut_test_clips(source, target, seconds):
    """Save a random clip of the given length from every wav in the source folder."""
    target.mkdir(parents=True, exist_ok=True)
    generator = np.random.default_rng(42)
    for path in sorted(source.glob("*.wav")):
        duration = sf.info(path).duration
        start = generator.uniform(0, max(duration - seconds, 0))
        samples, rate = read_segment(path, start, start + seconds)
        sf.write(target / f"{path.stem}_test.wav", samples, rate)
        print(f"{path.stem}: {start:.0f}-{start + seconds:.0f} s")
