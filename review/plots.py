import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config


def save_figure(figure, name):
    """Save a figure to the figures folder as PNG (plot_dpi) and PDF."""
    config.figures.mkdir(parents=True, exist_ok=True)
    figure.savefig(config.figures / f"{name}.png", dpi=config.plot_dpi, bbox_inches="tight")
    figure.savefig(config.figures / f"{name}.pdf", bbox_inches="tight")


def plot_rates(rates):
    """Plot characters per second of every segment, one colour per clip."""
    figure, axis = plt.subplots(figsize=(8, 3.5))
    for clip, own in rates.groupby("clip"):
        axis.scatter(own["start"], own["chars_per_sec"], label=clip, s=25)
    axis.set_xlabel("czas w nagraniu [s]")
    axis.set_ylabel("znaki na sekundę")
    axis.set_yscale("log")  # very short segments give huge values that would flatten the rest
    axis.set_title("Tempo mowy w segmentach")
    axis.legend(fontsize=8)
    save_figure(figure, "tempo_segments")
    return figure


def plot_disagreement(means):
    """Plot the mean word error rate of every model pair per clip."""
    table = means.pivot(index="pair", columns="clip", values="mean_wer")
    figure, axis = plt.subplots(figsize=(8, 3.5))
    table.plot.barh(ax=axis)
    axis.set_xlabel("średni WER między modelami")
    axis.set_ylabel("")
    axis.set_title("Niezgodność modeli (bez GT)")
    save_figure(figure, "model_disagreement")
    return figure


def plot_speech_methods(speech):
    """Plot the agreement of energy and Silero VAD with the words of the transcript per clip."""
    table = speech[speech["method"].isin(["energy", "silero"])]
    pivot = table.pivot(index="clip", columns="method", values="agreement")
    figure, axis = plt.subplots(figsize=(6, 3.5))
    pivot.plot.bar(ax=axis, rot=0)
    axis.set_ylim(0, 1)
    axis.set_ylabel("zgodność klatek ze słowami")
    axis.set_title("Wykrywanie mowy: energia vs Silero VAD")
    save_figure(figure, "speech_methods")
    return figure


def plot_blocks(blocks):
    """Plot the lengths of the speaker blocks (uninterrupted speech of one person)."""
    figure, axis = plt.subplots(figsize=(6, 3.5))
    axis.hist(pd.to_numeric(blocks["sec"]), bins=20, color="#2a78d6")
    axis.set_xlabel("długość bloku mówcy [s]")
    axis.set_ylabel("liczba bloków")
    axis.set_title("Bloki mówców bez przerwania")
    save_figure(figure, "speaker_blocks")
    return figure


def empty_note(axis, table):
    """Write "brak danych" on the axis of an empty table, tell if it was empty."""
    if table.empty:
        axis.text(0.5, 0.5, "brak danych", ha="center", va="center", transform=axis.transAxes)
    return table.empty


def finish(figure, axis, title, xlabel, ylabel, name):
    """Set the title and axis labels, save the figure and return it."""
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    save_figure(figure, name)
    return figure


def plot_counts(table, column, title, name):
    """Plot how many rows every value of a column has, one colour per clip."""
    figure, axis = plt.subplots(figsize=(8, 3.5))
    if not empty_note(axis, table):
        table.groupby([column, "clip"]).size().unstack(fill_value=0).plot.barh(ax=axis)
    return finish(figure, axis, title, "liczba", "", name)


def plot_hist(table, column, title, xlabel, name, limit=None):
    """Plot the distribution of a column, one outline per clip; limit draws the flag threshold."""
    figure, axis = plt.subplots(figsize=(8, 3.5))
    values = table.dropna(subset=[column]) if column in table else table.iloc[:0]
    if not empty_note(axis, values):
        edges = np.histogram_bin_edges(values[column].astype(float), bins=30)
        for clip, own in values.groupby("clip"):
            axis.hist(own[column].astype(float), bins=edges, histtype="step", linewidth=1.5, label=clip)
        if limit is not None:
            axis.axvline(limit, color="gray", linestyle="--", label=f"próg {limit}")
        axis.legend(fontsize=8)
    return finish(figure, axis, title, xlabel, "liczba", name)


def plot_columns(table, index, columns, title, ylabel, name):
    """Plot some columns of a table as grouped bars, one group per value of the index column(s)."""
    figure, axis = plt.subplots(figsize=(8, 3.5))
    if not empty_note(axis, table):
        table.set_index(index)[columns].astype(float).plot.bar(ax=axis)
        axis.tick_params(axis="x", labelsize=8)
    return finish(figure, axis, title, "", ylabel, name)


def plot_flags(flags):
    """Plot the number of automatic flags of every kind per clip."""
    return plot_counts(flags, "kind", "Wszystkie flagi według rodzaju", "flags_by_kind")


def plot_events(events):
    """Plot how many windows every model marks per sound event and clip, only for the events found."""
    found = events[(events["panns"] > 0) | (events["ast"] > 0)]
    names = found["label"] + " (" + found["clip"] + ")"
    figure, axis = plt.subplots(figsize=(8, 3.5))
    if not empty_note(axis, found):
        found.assign(name=names).set_index("name")[["panns", "ast"]].plot.barh(ax=axis)
    return finish(figure, axis, "Zdarzenia dźwiękowe: PANNs vs AST", "liczba okien", "", "events")
