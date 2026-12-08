import math

import soundfile as sf

import config
from core.audio_io import load_part


def clip_name(source, start, seconds):
    """Return the name of a clip, e.g. ami_60_5, or ami_full for a whole recording."""
    if seconds is None:
        return f"{source}_full"
    return f"{source}_{start}_{seconds}"


def split_parts(duration, size):
    """Return the (start, length) of consecutive parts of this size; the last one has what is left."""
    count = math.ceil(duration / size)
    return [(index * size, min(size, duration - index * size)) for index in range(count)]


def make_clip(source, name, start, length):
    """Return the description of a part of a source with its signal, read from the original file."""
    info = config.sources[source]
    return {
        "name": name,
        "source": source,
        "wav": info["wav"],
        "start": start,
        "sec": length,
        "language": info["language"],
        "signal": load_part(info["wav"], start, length),
    }


def clip_specs(source, seconds=None):
    """Return the (name, start, length) of the clips of a source.

    A set length (seconds or config.clip_sec) gives one clip from "start"; otherwise the whole recording,
    cut into parts (_p01, _p02, ...) when the source is in config.split_sec.
    """
    seconds = seconds or config.clip_sec
    info = config.sources[source]
    if seconds:
        return [(clip_name(source, info["start"], seconds), info["start"], seconds)]
    duration = sf.info(info["wav"]).duration
    if source not in config.split_sec:
        return [(clip_name(source, 0, None), 0, duration)]
    parts = split_parts(duration, config.split_sec[source])
    return [(f"{source}_p{number:02d}", start, length) for number, (start, length) in enumerate(parts, 1)]


def load_clip(source, seconds=None):
    """Return the first clip of a source (the only one unless it is split into parts)."""
    return make_clip(source, *clip_specs(source, seconds)[0])


def load_clips(seconds=None, sources=None):
    """Return all clips of the chosen sources (config.run_sources by default)."""
    chosen = sources or config.run_sources
    return [make_clip(source, *spec) for source in chosen for spec in clip_specs(source, seconds)]
