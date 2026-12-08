import pandas as pd
import torch
from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate

from core.system_metrics import cache_path, save_table


def load_pipeline(model, token, device):
    """Load a pyannote pipeline and move it to the device."""
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(model, token=token)
    return pipeline.to(torch.device(device))


def set_params(pipeline, params):
    """Set pipeline parameters given as {'clustering.threshold': 0.5}."""
    for path, value in params.items():
        *parents, name = path.split(".")
        target = pipeline
        for part in parents:
            target = getattr(target, part)
        setattr(target, name, value)


def run_diarization(pipeline, signal, rate, call_args):
    """Run the pipeline on a mono signal, return table with overlapping and exclusive speaker turns."""
    audio = {"waveform": torch.from_numpy(signal).float().unsqueeze(0), "sample_rate": rate}
    output = pipeline(audio, **call_args)
    regular = to_table(output.speaker_diarization, "regular")
    exclusive = to_table(output.exclusive_speaker_diarization, "exclusive")
    return pd.concat([regular, exclusive], ignore_index=True)


def to_table(annotation, kind):
    """Convert an Annotation to a table with start, end, speaker and kind."""
    rows = []
    for segment, _, speaker in annotation.itertracks(yield_label=True):
        rows.append({"start": segment.start, "end": segment.end, "speaker": speaker, "kind": kind})
    return pd.DataFrame(rows, columns=["start", "end", "speaker", "kind"])


def to_annotation(table):
    """Convert a table with start, end and speaker to an Annotation."""
    annotation = Annotation()
    for row in table.itertuples():
        annotation[Segment(row.start, row.end)] = row.speaker
    return annotation


def region_uem(reference, duration):
    """Return the regions where reference speakers overlap and where they do not."""
    overlap = reference.get_overlap()
    whole = Timeline([Segment(0, duration)])
    return {"overlap": overlap, "no_overlap": whole.extrude(overlap)}


def diarization_scores(reference, hypothesis, collar, uem=None):
    """Return DER with its parts and JER of one meeting (optionally only inside uem)."""
    der = DiarizationErrorRate(collar=collar)
    parts = der(reference, hypothesis, uem=uem, detailed=True)
    total = parts["total"] or 1.0
    jer = JaccardErrorRate(collar=collar)
    return {
        "der": parts["diarization error rate"],
        "miss": parts["missed detection"] / total,
        "false_alarm": parts["false alarm"] / total,
        "confusion": parts["confusion"] / total,
        "jer": jer(reference, hypothesis, uem=uem),
    }


def speaker_scores(reference, hypothesis, collar):
    """Return per reference speaker: speech time, recall and Jaccard error against its matched hypothesis speaker."""
    mapping = DiarizationErrorRate(collar=collar).optimal_mapping(reference, hypothesis)
    matched = {ref: hyp for hyp, ref in mapping.items()}
    rows = []
    for speaker in reference.labels():
        ref_time = reference.label_timeline(speaker).support()
        hyp_time = hypothesis.label_timeline(matched[speaker]).support() if speaker in matched else Timeline()
        common = ref_time.crop(hyp_time).duration()
        union = ref_time.duration() + hyp_time.duration() - common
        rows.append(
            {
                "speaker": speaker,
                "speech_time": ref_time.duration(),
                "recall": common / ref_time.duration(),
                "jer": 1 - common / union if union else 0.0,
            }
        )
    return pd.DataFrame(rows)


def diarize_meetings(name, params, signals, references, config, token):
    """Diarize every meeting with one setting; results are cached as CSV, the model loads only when needed."""
    folder = config.system_test
    folder.mkdir(parents=True, exist_ok=True)
    tables = {}
    pipeline = None
    for meeting, (signal, rate) in signals.items():
        path = cache_path(config, "diar", name, meeting)
        if not path.exists():
            if pipeline is None:
                pipeline = load_pipeline(config.diar_model, token, config.device)
                set_params(pipeline, params.get("pipeline", {}))
            call = dict(params.get("call", {}))
            if call.get("num_speakers") == "oracle":
                call["num_speakers"] = references[meeting]["speaker"].nunique()
            save_table(run_diarization(pipeline, signal, rate, call), path)
        tables[meeting] = pd.read_csv(path)
    return tables
