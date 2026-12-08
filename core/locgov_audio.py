import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sounddevice as sd
import soundfile as sf
from IPython.display import Audio, display

from core import config


def window_energy(path, window):
    """Return RMS energy in dB for every window (seconds) of a wav file."""
    sample_rate = sf.info(path).samplerate
    values = []
    for block in sf.blocks(path, blocksize=int(window * sample_rate), dtype="float32"):
        rms = np.sqrt(np.mean(block**2))
        values.append(20 * np.log10(rms + 1e-10))
    return np.array(values)


def reference_mask(utterances, n_windows, window):
    """Return True for every window that has reference speech."""
    mask = np.zeros(n_windows, dtype=bool)
    for row in utterances.itertuples():
        first = int(row.start // window)
        last = int(row.end // window) + 1
        mask[first:last] = True
    return mask


def noise_floor(energy):
    """Return the energy (dB) of the quietest windows."""
    return np.percentile(energy, config.locgov_noise_percentile)


def energy_speech(energy):
    """Return True for windows clearly louder than the noise floor."""
    return energy > noise_floor(energy) + config.locgov_speech_margin_db


def overlap_seconds(utterances):
    """Return total seconds where an utterance starts before the previous one ended."""
    ordered = utterances.sort_values("start")
    previous_end = ordered["end"].shift().fillna(0)
    overlap = np.minimum(previous_end, ordered["end"]) - ordered["start"]
    return overlap.clip(lower=0).sum()


def audio_summary(energy, mask, utterances):
    """Return key numbers: energy in vs. outside reference speech, agreement and overlap."""
    n = min(len(energy), len(mask))
    energy, mask = energy[:n], mask[:n]
    detected = energy_speech(energy)
    return {
        "hours": n * config.locgov_window / 3600,
        "mean_db_speech": energy[mask].mean(),
        "mean_db_no_speech": energy[~mask].mean(),
        "noise_floor_db": noise_floor(energy),
        "reference_speech_pct": 100 * mask.mean(),
        "energy_speech_pct": 100 * detected.mean(),
        "agreement_pct": 100 * (detected == mask).mean(),
        "overlap_pct": 100 * overlap_seconds(utterances) / (n * config.locgov_window),
    }


def loudest_moments(energy, utterances, top):
    """Return the loudest windows with the reference speaker and text at that time."""
    rows = []
    for index in np.argsort(energy)[::-1][:top]:
        second = index * config.locgov_window
        now = utterances[(utterances["start"] <= second) & (utterances["end"] >= second)]
        speaker = now["speaker"].iloc[0] if len(now) else ""
        text = now["text"].iloc[0] if len(now) else ""
        rows.append({"minute": round(second / 60, 1), "db": round(energy[index], 1), "speaker": speaker, "text": text})
    return pd.DataFrame(rows)


def analyse_sessions(utterances, audio_folder):
    """Return one summary row per downloaded session."""
    rows = {}
    for path in sorted(audio_folder.glob("*.wav")):
        session = utterances[utterances["sitting_id"] == path.stem]
        energy = window_energy(path, config.locgov_window)
        mask = reference_mask(session, len(energy), config.locgov_window)
        rows[path.stem] = audio_summary(energy, mask, session)
    return pd.DataFrame(rows).T.round(1)


def plot_energy(energy, mask, minutes):
    """Plot energy of the first minutes and shade the windows with reference speech."""
    count = int(minutes * 60 / config.locgov_window)
    energy, mask = energy[:count], mask[:count]
    time = np.arange(len(energy)) * config.locgov_window / 60
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(time, energy, linewidth=0.8)
    ax.fill_between(time, energy.min(), energy.max(), where=mask[: len(energy)], alpha=0.2, label="Mowa wg referencji")
    ax.set_xlabel("Czas [min]")
    ax.set_ylabel("Energia [dB]")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False)
    return fig


def list_sittings(audio_folder):
    """Return ids of all downloaded sessions."""
    return [path.stem for path in sorted(audio_folder.glob("*.wav"))]


def find_overlaps(utterances):
    """Return overlapping utterance pairs, longest overlap first."""
    ordered = utterances.sort_values("start").reset_index(drop=True)
    previous = ordered.shift()
    end = np.minimum(previous["end"], ordered["end"])
    overlap = end - ordered["start"]
    pairs = pd.DataFrame(
        {
            "start": ordered["start"],
            "end": end,
            "seconds": overlap,
            "speaker_first": previous["speaker"],
            "text_first": previous["text"],
            "speaker_second": ordered["speaker"],
            "text_second": ordered["text"],
        }
    )
    pairs = pairs[pairs["seconds"] > 0]
    return pairs.sort_values("seconds", ascending=False).reset_index(drop=True)


def read_segment(path, start, end):
    """Return audio samples and sample rate between two times (seconds)."""
    sample_rate = sf.info(path).samplerate
    first = int(max(start, 0) * sample_rate)
    samples, _ = sf.read(path, start=first, stop=int(end * sample_rate), dtype="float32")
    return samples, sample_rate


def play_segment(path, start, end, use_system_audio=True):
    """Play a fragment of a wav file (start/end as in read_segment)."""
    samples, sample_rate = read_segment(path, start, end)

    if use_system_audio:
        sd.stop()                 # przerwij poprzednie odtwarzanie
        sd.play(samples, sample_rate)
        sd.wait()                 # usuń, jeśli nie chcesz blokować komórki
    else:
        display(Audio(samples, rate=sample_rate))


def show_overlaps(path, utterances, top):
    """Play the longest overlaps and print who said what."""
    context = config.locgov_overlap_context
    for row in find_overlaps(utterances).head(top).itertuples():
        print(f"{row.start:.1f}-{row.end:.1f} s, nakladanie {row.seconds:.1f} s")
        print(f"  {row.speaker_first}: {row.text_first}")
        print(f"  {row.speaker_second}: {row.text_second}")
        play_segment(path, row.start - context, row.end + context)


def speech_threshold(energy, mask):
    """Return the dB level above which a window sounds like speech."""
    speech = energy[mask]
    return speech.mean() - config.locgov_tolerance * speech.std()


def find_runs(flags):
    """Return (first, last) indices of every run of True values."""
    padded = np.concatenate([[False], flags, [False]]).astype(int)
    changes = np.diff(padded)
    firsts = np.where(changes == 1)[0]
    lasts = np.where(changes == -1)[0]
    return list(zip(firsts, lasts))


def unreferenced_speech(energy, mask):
    """Return fragments that sound like speech but have no reference, loudest first."""
    n = min(len(energy), len(mask))
    energy, mask = energy[:n], mask[:n]
    sounds_like_speech = energy >= speech_threshold(energy, mask)
    window = config.locgov_window
    rows = []
    for first, last in find_runs(sounds_like_speech & ~mask):
        seconds = (last - first) * window
        if seconds < config.locgov_min_fragment:
            continue
        rows.append({"start": first * window, "end": last * window, "seconds": seconds, "db": energy[first:last].mean()})
    fragments = pd.DataFrame(rows, columns=["start", "end", "seconds", "db"])
    return fragments.sort_values("db", ascending=False).reset_index(drop=True)


def show_unreferenced(path, fragments, top):
    """Play the loudest fragments that have speech but no reference."""
    print(f"liczba fragmentow: {len(fragments)}")
    for row in fragments.head(top).itertuples():
        print(f"{row.start:.0f}-{row.end:.0f} s, {row.seconds:.0f} s, {row.db:.1f} dB")
        play_segment(path, row.start, row.end)
