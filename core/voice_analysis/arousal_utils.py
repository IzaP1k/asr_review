import textwrap

import matplotlib as mpl
import pandas as pd

from core import voice_utils as vu
from core.voice_analysis import voice_analysis_config as config


def turn_features(signal, sr, turns):
    """Return arousal markers of every utterance long enough for stable voice features."""
    rows = []
    for _, turn in turns.iterrows():
        length = turn["end"] - turn["start"]
        if length < config.min_turn_sec:
            continue
        part = vu.cut(signal, sr, turn["start"], turn["end"])
        smile = vu.opensmile_features(part, sr)
        row = {name: smile[column] for name, column in config.arousal_columns.items()}
        row["words_per_min"] = 60 * len(turn["text"].split()) / length
        row["silence_ratio"] = vu.pause_features(part, sr)["silence_ratio"]
        row.update(
            speaker=turn["speaker"],
            start=turn["start"],
            end=turn["end"],
            time=(turn["start"] + turn["end"]) / 2,
            text=turn["text"],
        )
        rows.append(row)
    return pd.DataFrame(rows)


def speaker_zscores(features):
    """Return markers as z-scores against the speaker's own average (baseline)."""
    columns = list(config.arousal_signs)
    grouped = features.groupby("speaker")[columns]
    return (features[columns] - grouped.transform("mean")) / grouped.transform("std")


def toward_arousal(zscores):
    """Flip markers that fall with arousal, so a positive value always means more arousal."""
    return zscores * pd.Series(config.arousal_signs)


def arousal_index(zscores):
    """Return one number per utterance: mean of the markers pointing toward arousal."""
    return toward_arousal(zscores).mean(axis=1)


def map_speakers(diarization, turns):
    """Rename diarized speakers to transcript speakers by the largest overlap."""
    names = vu.overlap_matrix(diarization, turns).idxmax(axis=1)
    mapped = diarization.copy()
    mapped["speaker"] = mapped["speaker"].map(names)
    return mapped


def find_interruptions(diarization):
    """Return moments when a speaker starts talking while someone else still speaks."""
    rows = []
    for _, first in diarization.iterrows():
        for _, second in diarization.iterrows():
            same = first["speaker"] == second["speaker"]
            if not same and first["start"] < second["start"] < first["end"]:
                rows.append(
                    {
                        "time": second["start"],
                        "speaker": second["speaker"],
                        "overlap": min(first["end"], second["end"]) - second["start"],
                        "takes_over": second["end"] > first["end"],
                    }
                )
    return pd.DataFrame(rows, columns=["time", "speaker", "overlap", "takes_over"])


def set_plot_style():
    """Set matplotlib colors and spines for the arousal charts."""
    colors = config.plot_colors
    mpl.rcParams.update(
        {
            "figure.facecolor": colors["surface"],
            "axes.facecolor": colors["surface"],
            "savefig.facecolor": colors["surface"],
            "text.color": colors["text"],
            "axes.labelcolor": colors["text"],
            "axes.edgecolor": colors["grid"],
            "xtick.color": colors["muted"],
            "ytick.color": colors["muted"],
            "axes.grid": True,
            "grid.color": colors["grid"],
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "lines.linewidth": 2,
            "font.size": 10,
        }
    )


def hover_text(row, direction_row):
    """Return the tooltip: who, when, arousal, strongest markers and the utterance text."""
    top = direction_row.nlargest(3)
    strongest = ", ".join(f"{name} {value:+.1f}" for name, value in top.items())
    text = "<br>".join(textwrap.wrap(row["text"], 60))
    return (
        f"<b>{row['speaker']}</b>, {row['start']:.0f} s<br>"
        f"pobudzenie: {row['arousal']:.2f}<br>"
        f"najsilniejsze: {strongest}<br><br>{text}"
    )


def arousal_hover_chart(features, direction):
    """Return an interactive line chart of arousal; hovering a point shows the utterance."""
    import plotly.graph_objects as go

    colors = config.plot_colors
    fig = go.Figure()
    for speaker, own in features.groupby("speaker"):
        texts = [hover_text(row, direction.loc[i]) for i, row in own.iterrows()]
        fig.add_trace(
            go.Scatter(
                x=own["time"],
                y=own["arousal"],
                mode="lines+markers",
                name=speaker,
                line={"color": config.speaker_colors[speaker], "width": 2},
                marker={"size": 9},
                text=texts,
                hovertemplate="%{text}<extra></extra>",
            )
        )
    fig.add_hline(y=0, line_color=colors["muted"], line_width=1)
    fig.update_layout(
        paper_bgcolor=colors["surface"],
        plot_bgcolor=colors["surface"],
        font={"color": colors["text"]},
        xaxis={"title": "Czas rozmowy [s]", "gridcolor": colors["grid"]},
        yaxis={"title": "Wskaźnik pobudzenia (z-score)", "gridcolor": colors["grid"]},
        hoverlabel={"bgcolor": colors["surface"], "font_color": colors["text"], "align": "left"},
        legend={"orientation": "h", "y": 1.1},
        height=450,
        margin={"l": 60, "r": 20, "t": 40, "b": 50},
    )
    return fig
