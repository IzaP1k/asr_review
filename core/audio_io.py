import soundfile as sf
from scipy.signal import resample_poly

sample_rate = 16000


def to_mono_16k(signal, rate):
    """Return the signal as mono float32 at 16 kHz."""
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    if rate != sample_rate:
        signal = resample_poly(signal, sample_rate, rate).astype("float32")
    return signal


def load_part(path, start, seconds):
    """Read only seconds of a wav file from start (in seconds) as mono float32 at 16 kHz."""
    rate = sf.info(path).samplerate
    first = int(start * rate)
    last = first + int(seconds * rate)
    signal, _ = sf.read(path, start=first, stop=last, dtype="float32")
    return to_mono_16k(signal, rate)
