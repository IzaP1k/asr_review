"""Proposal of removing words written twice in overlapped speech; the transcript itself is not changed."""

import json
import re

import config

reasons = {
    "echo": "echo słów u dwóch mówców",
    "longer": "zostaje dłuższa wypowiedź",
    "speaker": "zostaje ta bez flagi mówcy",
    "confidence": "zostaje ta o wyższej pewności",
}


def spoken_words(segment):
    """Return the words of a segment without punctuation; a part starting with "-" belongs to the word before."""
    words = []
    for word in segment["words"]:
        text = re.sub(r"[^\w]+", "", word["w"].lower())
        if not text:
            continue
        raw = word["w"].strip()
        if words and raw.startswith("-"):
            joined = {"text": words[-1]["text"] + text, "raw": words[-1]["raw"] + raw, "end": word["end"]}
            words[-1] = {**words[-1], **joined}
            continue
        words.append({"text": text, "raw": raw, "start": word["start"], "end": word["end"], "conf": word["conf"]})
    return words


def same_word(first, second):
    """Tell if two words are a repetition: equal, or one is a cut off start of the other, and close in time.

    Close means sounding at the same time (a stretched word may start much earlier) or, for equal words,
    starting within repeat_window_sec.
    """
    together = first["start"] < second["end"] and second["start"] < first["end"]
    if not together and abs(first["start"] - second["start"]) > config.repeat_window_sec:
        return False
    if first["text"] == second["text"]:
        return True
    cut = first["text"].startswith(second["text"]) or second["text"].startswith(first["text"])
    return together and cut


def repeats(short, long):
    """Tell if every word of the shorter list has its own repetition in the longer one."""
    free = list(long)
    for word in short:
        found = next((other for other in free if same_word(word, other)), None)
        if found is None:
            return False
        free.remove(found)
    return bool(short)


def mean_conf(words):
    """Return the mean confidence of the words (0 when unknown)."""
    values = [word["conf"] for word in words if word["conf"] is not None]
    return sum(values) / len(values) if values else 0.0


def choose(first, second, flagged):
    """Return (kept, dropped, reason) of two repeated segments, each given as (segment, words)."""
    if len(first[1]) != len(second[1]):
        longer, shorter = sorted([first, second], key=lambda item: len(item[1]), reverse=True)
        return longer, shorter, "longer"
    marked = [item[0]["id"] in flagged for item in (first, second)]
    if first[0]["speaker"] != second[0]["speaker"] and marked[0] != marked[1]:
        return (second, first, "speaker") if marked[0] else (first, second, "speaker")
    better, worse = sorted([first, second], key=lambda item: mean_conf(item[1]), reverse=True)
    return better, worse, "confidence"


def overlapping(first, second):
    """Tell if two segments are spoken at the same time long enough to be compared."""
    together = min(first["end"], second["end"]) - max(first["start"], second["start"])
    shorter = min(first["end"] - first["start"], second["end"] - second["start"])
    long_enough = round(together, 3) >= config.repeat_min_overlap_sec
    covered = shorter < config.repeat_short_sec and round(together, 3) >= round(config.repeat_short_share * shorter, 3)
    return together > 0 and (long_enough or covered)


def all_words(items):
    """Return the words of all segments in time order, each with its segment, speaker and id (segment, position)."""
    words = []
    for segment, own in items:
        for index, word in enumerate(own):
            info = {"id": (segment["id"], index), "segment": segment["id"], "speaker": segment["speaker"]}
            words.append({**word, **info})
    return sorted(words, key=lambda word: word["start"])


def echo_pairs(words):
    """Return pairs of the same word of two speakers starting almost together (one sound written twice)."""
    used = set()
    pairs = []
    for index, first in enumerate(words):
        for second in words[index + 1 :]:
            if round(second["start"] - first["start"], 3) > config.echo_start_sec:
                break
            free = first["id"] not in used and second["id"] not in used
            if free and first["speaker"] != second["speaker"] and same_word(first, second):
                pairs.append(tuple(sorted([first, second], key=lambda word: word["speaker"])))
                used.update([first["id"], second["id"]])
    return pairs


def echo_chains(pairs):
    """Join the echoes of the same two speakers that follow each other closely."""
    chains = []
    last = {}
    for pair in sorted(pairs, key=lambda pair: pair[0]["start"]):
        speakers = (pair[0]["speaker"], pair[1]["speaker"])
        chain = last.get(speakers)
        if chain and pair[0]["start"] - chain[-1][0]["end"] <= config.echo_gap_sec:
            chain.append(pair)
            continue
        last[speakers] = [pair]
        chains.append(last[speakers])
    return chains


def losing_side(chain, items, flagged):
    """Return which of the two speakers of a chain loses its words (0 or 1).

    The speaker with more other words in the touched segments keeps the fragment, then the one without a speaker
    flag, then the one with the higher confidence.
    """
    echoed = {word["id"] for pair in chain for word in pair}
    scores = []
    for side in (0, 1):
        words = [pair[side] for pair in chain]
        segments = {word["segment"] for word in words}
        others = sum((number, i) not in echoed for number in segments for i in range(len(items[number][1])))
        scores.append((others, not segments & flagged, mean_conf(words)))
    return 0 if scores[0] < scores[1] else 1


def echo_removals(items, flagged):
    """Return {word id: (reason, segment that keeps the word, chain number)} for the echoes of every chain."""
    removals = {}
    for number, chain in enumerate(echo_chains(echo_pairs(all_words(items.values())))):
        lost = losing_side(chain, items, flagged)
        for pair in chain:
            removals[pair[lost]["id"]] = ("echo", pair[1 - lost]["segment"], number)
    return removals


def segment_removals(items, flagged, removals):
    """Add the removals of whole segments that repeat another segment of the overlap (looser word times)."""
    echoed = {number for number, _ in removals} | {value[1] for value in removals.values()}
    ordered = sorted(items.values(), key=lambda item: item[0]["start"])
    dropped = set()
    for index, first in enumerate(ordered):
        for second in ordered[index + 1 :]:
            numbers = {first[0]["id"], second[0]["id"]}
            if numbers & dropped or not overlapping(first[0], second[0]):
                continue
            short, long = sorted([first, second], key=lambda item: len(item[1]))
            if not repeats(short[1], long[1]):
                continue
            kept, lost, reason = choose(first, second, flagged)
            if lost[0]["id"] in echoed:
                continue
            dropped.add(lost[0]["id"])
            for position in range(len(lost[1])):
                removals[(lost[0]["id"], position)] = (reason, kept[0]["id"], None)


def fragments(removals):
    """Group the removals into fragments: segments connected by a removed word or by the same chain of echoes."""
    groups = []
    for word, (reason, keeper, chain) in removals.items():
        chains = set() if chain is None else {chain}
        group = {"segments": {word[0], keeper}, "words": {word}, "reasons": {reason}, "chains": chains}
        for other in [g for g in groups if g["segments"] & group["segments"] or g["chains"] & group["chains"]]:
            groups.remove(other)
            group = {name: group[name] | other[name] for name in group}
        groups.append(group)
    return groups


def card_key(group, before):
    """Return the id of a card; "dropped-kept" when one whole segment of two is removed, else the removed words.

    The short form is the one of the first version of the proposals, so judgements of unchanged proposals stay.
    """
    gone = [part for part in before if all(word["drop"] for word in part["words"])]
    stay = [part for part in before if not any(word["drop"] for word in part["words"])]
    if len(before) == 2 and len(gone) == 1 and len(stay) == 1:
        return f"{gone[0]['id']}-{stay[0]['id']}"
    return ",".join(f"{number}.{position}" for number, position in sorted(group["words"]))


def fragment_card(group, items):
    """Return a fragment as shown on the page: the segments before (removed words marked) and the text after."""
    before = []
    after = {}
    for segment, words in sorted((items[number] for number in group["segments"]), key=lambda item: item[0]["start"]):
        marked = [{"text": w["raw"], "drop": (segment["id"], i) in group["words"]} for i, w in enumerate(words)]
        before.append({"id": segment["id"], "speaker": segment["speaker"], "words": marked})
        left = [word["text"] for word in marked if not word["drop"]]
        if left:
            after.setdefault(segment["speaker"], []).extend(left)
    key = card_key(group, before)
    reason = ", ".join(reasons[name] for name in reasons if name in group["reasons"])
    text = [{"speaker": speaker, "text": " ".join(words)} for speaker, words in after.items()]
    return {"key": key, "anchor": before[0]["id"], "reason": reason, "before": before, "after": text}


def propose(segments, flagged):
    """Return the fragments with words proposed for removal; flagged = ids of the segments with a speaker flag.

    First echoes: the same word of two speakers starting almost together, joined into chains with one loser.
    Then whole segments repeating an overlapping segment (see overlapping).
    """
    items = {segment["id"]: (segment, spoken_words(segment)) for segment in segments}
    removals = echo_removals(items, flagged)
    segment_removals(items, flagged, removals)
    found = [fragment_card(group, items) for group in fragments(removals)]
    return sorted(found, key=lambda card: items[card["anchor"]][0]["start"])


def save_proposals(folder, segments, flagged):
    """Save proposals.json next to chat.json, return the proposals."""
    found = propose(segments, flagged)
    (folder / "proposals.json").write_text(json.dumps(found, ensure_ascii=False))
    return found
