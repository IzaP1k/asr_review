import json
import re
from datetime import datetime

import pandas as pd

import config


def clean_user(name):
    """Return a safe user name for a folder: lower case letters, digits, '_' and '-'."""
    name = name.strip().lower().replace(" ", "_")
    return re.sub(r"[^a-z0-9ąćęłńóśźż_-]", "", name)


def empty_state():
    """Return the annotations of one person for one clip before anything was done."""
    return {"ratings": {}, "verdicts": {}, "manual": [], "proposals": {}}


def state_path(user, clip, folder=None):
    """Return the file with the annotations of one person for one clip."""
    folder = folder or config.annotations_out
    return folder / clean_user(user) / f"{clip}.json"


def load_state(user, clip, folder=None):
    """Return the saved annotations of one person for one clip (empty when there are none)."""
    path = state_path(user, clip, folder)
    if not path.exists():
        return empty_state()
    return json.loads(path.read_text())


def save_state(user, clip, state, folder=None):
    """Save the annotations of one person for one clip (written in one step), return the path."""
    path = state_path(user, clip, folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamped = {**empty_state(), **state, "user": clean_user(user), "clip": clip}
    stamped["saved"] = datetime.now().isoformat(timespec="seconds")
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(stamped, ensure_ascii=False, indent=1))
    temp.replace(path)
    return path


def all_states(folder=None):
    """Return every saved annotation file of every person."""
    folder = folder or config.annotations_out
    return [json.loads(path.read_text()) for path in sorted(folder.glob("*/*.json"))]


def rating_rows(state):
    """Return the segment ratings of one file as rows."""
    rows = []
    for segment_id, value in state["ratings"].items():
        rows.append({"user": state["user"], "clip": state["clip"], "segment_id": int(segment_id), **value})
    return rows


def verdict_rows(state):
    """Return the verdicts on the automatic flags of one file as rows (kind, start, end, detail from the key)."""
    rows = []
    for key, value in state["verdicts"].items():
        kind, start, end, detail = key.split("|", 3)
        if kind in config.info_kinds + config.removed_kinds:  # saved before these stopped being judged
            continue
        flag = {"kind": kind, "start": float(start), "end": float(end), "detail": detail}
        rows.append({"user": state["user"], "clip": state["clip"], "key": key, **flag, **value})
    return rows


def manual_rows(state):
    """Return the own flags of one file as rows."""
    return [{"user": state["user"], "clip": state["clip"], **flag} for flag in state["manual"]]


def collect_proposals(folder=None):
    """Return the judgements of all people on the proposals of removing repeated words."""
    rows = []
    for state in all_states(folder):
        for key, value in state.get("proposals", {}).items():
            rows.append({"user": state["user"], "clip": state["clip"], "key": key, **value})
    return pd.DataFrame(rows, columns=["user", "clip", "key", "verdict", "note"])


def collect(folder=None):
    """Return three tables of all people and clips: segment ratings, verdicts on automatic flags, own flags."""
    states = all_states(folder)
    ratings = [row for state in states for row in rating_rows(state)]
    verdicts = [row for state in states for row in verdict_rows(state)]
    manual = [row for state in states for row in manual_rows(state)]
    return pd.DataFrame(ratings), pd.DataFrame(verdicts), pd.DataFrame(manual)


def flag_precision(verdicts, by=("kind",)):
    """Return per flag kind how many flags were judged and the share judged correct (confirmed)."""
    if verdicts.empty:
        return pd.DataFrame(columns=[*by, "judged", "confirmed", "precision"])
    judged = verdicts.assign(confirmed=verdicts["verdict"] == "confirmed")
    summary = judged.groupby(list(by))["confirmed"].agg(judged="count", confirmed="sum", precision="mean")
    return summary.round(3).reset_index()


def user_agreement(verdicts):
    """Return the flags judged by more than one person with the share of people who confirmed them."""
    if verdicts.empty:
        return pd.DataFrame(columns=["clip", "key", "people", "confirmed_share"])
    judged = verdicts.assign(confirmed=verdicts["verdict"] == "confirmed")
    summary = judged.groupby(["clip", "key"])["confirmed"].agg(people="count", confirmed_share="mean")
    return summary[summary["people"] > 1].round(3).reset_index()
