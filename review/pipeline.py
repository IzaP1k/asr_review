import os

import pandas as pd

import config
from review import audio_checks as audio
from review import disagreement, flags, outliers, runs
from review import speaker_checks as speakers
from review import text_checks as text
from review.cache import cached
from review.page import page_url, save_chat
from review.proposals import save_proposals
from review.spans import pair_overlaps

junk_method_names = ["wordfreq", "trigram", "heuristic"]


def text_part(result, words, trigram):
    """Return the text checks of a clip: tempo, word times, repetitions, junk words, confidence, disagreement."""
    segments = result.segments_table
    texts = runs.model_texts(result, words)
    return {
        "texts": texts,
        "rates": text.rate_flags(text.segment_rates(segments)),
        "word_times": text.word_time_flags(result.words),
        "repetitions": text.repetition_table(segments),
        "junk": text.junk_table(words[config.base_model], trigram),
        "confidence": text.segment_confidence(result.words, segments),
        "disagreement": disagreement.segment_disagreement(texts),
    }


def audio_part(clip, result, folder):
    """Return the audio checks of a clip: speech methods, loud moments, clipping, SNR and sound events."""
    signal = clip["signal"]
    times, masks = cached(folder, "speech", lambda: audio.speech_methods(signal, result.words))
    panns = cached(folder, "panns", lambda: audio.panns_scores(signal))
    ast = cached(folder, "ast", lambda: audio.ast_scores(signal))
    return {
        "speech": audio.speech_comparison(masks),
        "silence_text": audio.silence_text_spans(times, masks),
        "loud": audio.loud_moments(signal),
        "clipping": audio.clipping_share(signal),
        "snr": audio.segment_snr(signal, result.segments_table),
        "events_panns": panns,
        "events_ast": ast,
        "events": audio.event_comparison(panns, ast),
    }


def speaker_part(clip, result, features, folder):
    """Return the speaker checks of a clip: overlap (diarization vs OSD), short turns, changes, blocks, consistency."""
    token = os.getenv("HF_TOKEN")
    segments = result.segments_table
    diar_overlaps = pair_overlaps(result.turns)
    osd = cached(folder, "osd", lambda: speakers.osd_spans(clip["signal"], token))
    embeddings = cached(folder, "embeddings", lambda: speakers.segment_embeddings(clip["signal"], segments, token))
    blocks = speakers.speaker_blocks(segments)
    return {
        "diar_overlaps": diar_overlaps,
        "osd": osd,
        "overlap": speakers.overlap_comparison(diar_overlaps, osd, clip["sec"]),
        "short_turns": speakers.short_turns(result.turns),
        "mid_sentence": speakers.mid_sentence_changes(segments),
        "blocks": blocks,
        "block_summary": speakers.block_summary(blocks),
        "consistency": speakers.speaker_consistency(segments, embeddings),
        "f0_jumps": speakers.f0_jumps(features),
    }


def junk_methods(row):
    """Return the names of the junk methods that flag a word."""
    found = [method for method in junk_method_names if row[method]]
    return ", ".join(found)


def junk_flags(junk):
    """Return the words flagged by at least one junk method, with the word and the methods as detail."""
    if junk.empty:
        return junk
    flagged = junk[junk[junk_method_names].any(axis=1)]
    names = [junk_methods(row) for _, row in flagged.iterrows()]
    details = [f"{word} ({found})" for word, found in zip(flagged["word"], names)]
    return flagged.assign(detail=details)


def feature_flags(table):
    """Return the feature outliers with the feature and its value as detail."""
    details = []
    for row in table.itertuples():
        side = "powyżej" if row.value > row.typical else "poniżej"
        name = config.voice_names.get(row.feature, row.feature)
        details.append(f"{name}: {side} normy mówcy ({row.value:g}, zwykle {row.typical:g})")
    return table.assign(detail=details)


def collect_flags(checks, segments):
    """Return all flags of a clip in one table."""
    feature_rows = feature_flags(checks["outliers"])
    parts = [
        flags.segment_flags(checks["rates"], segments, "tempo", "chars_per_sec"),
        flags.segment_flags(checks["repetitions"], segments, "repetition", "compression"),
        flags.segment_flags(checks["confidence"], segments, "confidence", "conf_mean"),
        flags.segment_flags(checks["disagreement"], segments, "disagreement", "wer_max"),
        flags.segment_flags(checks["consistency"], segments, "speaker", "distance"),
        flags.segment_flags(checks["mid_sentence"].assign(detail="mid_sentence"), segments, "speaker", "detail"),
        flags.segment_flags(checks["f0_jumps"], segments, "f0_jump", "detail"),
        flags.segment_flags(feature_rows, segments, "feature", "detail"),
        flags.span_flags(checks["word_times"], "word_time", "word"),
        flags.span_flags(junk_flags(checks["junk"]), "junk", "detail"),
        flags.span_flags(checks["silence_text"], "text_in_silence"),
        flags.span_flags(checks["loud"], "loud"),
        flags.span_flags(checks["osd"], "overlap_osd"),
        flags.span_flags(audio.event_spans(checks["events_panns"], "panns"), "event", "label"),
        flags.span_flags(audio.event_spans(checks["events_ast"], "ast"), "event", "label"),
    ]
    return flags.all_flags(parts)


def gather(all_checks, key):
    """Return one table of all clips for a check (a dict check becomes one row), with the clip name."""
    tables = []
    for name, checks in all_checks.items():
        value = checks[key]
        table = pd.DataFrame([value]) if isinstance(value, dict) else value
        tables.append(table.assign(clip=name))
    return pd.concat(tables, ignore_index=True)


def review_clip(clip, trigram):
    """Run everything on one clip, save flags.csv, chat.json and the page; return all tables."""
    result, words = runs.run_clip(clip)
    folder = runs.base_pipeline(clip["language"]).folder(clip["name"])
    features = cached(folder, "features", lambda: outliers.segment_features(result))
    checks = {"result": result, "words": words, "features": features}
    checks["outliers"] = outliers.outlier_table(features)
    checks.update(text_part(result, words, trigram))
    checks.update(audio_part(clip, result, folder))
    checks.update(speaker_part(clip, result, features, folder))
    segments = result.segments_table
    checks["flags"] = collect_flags(checks, segments)
    out = config.review_out / clip["name"]
    out.mkdir(parents=True, exist_ok=True)
    checks["flags"].to_csv(out / "flags.csv", index=False)
    data = flags.chat_data(clip, segments, checks["texts"], checks["flags"])
    save_chat(data, out)
    speaker_flags = checks["flags"][checks["flags"]["kind"] == "speaker"]
    save_proposals(out, result.segments, set(speaker_flags["segment_id"]))
    checks["page"] = page_url(clip["name"])
    return checks
