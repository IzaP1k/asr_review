import json

import config


def plain_value(value):
    """Return numpy values as plain Python values for JSON."""
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def save_chat(data, folder):
    """Save chat.json (data of the review page) in the folder, return its path."""
    path = folder / "chat.json"
    path.write_text(json.dumps(data, ensure_ascii=False, default=plain_value))
    return path


def page_settings():
    """Return the labels used on the page (from the config)."""
    return {
        "ratings": config.rating_labels,
        "verdicts": config.verdict_labels,
        "manual": config.manual_kinds,
        "ok_rejects": config.ok_rejects,
        "proposals": config.proposal_labels,
        "info_kinds": config.info_kinds,
        "help": {
            "flags": config.flag_help,
            "verdicts": config.verdict_help,
            "ratings": config.rating_help,
            "manual": config.manual_help,
        },
    }


def render_page(data):
    """Return the review page: the template with the chat data and the labels inside."""
    page = {**data, "labels": page_settings()}
    text = json.dumps(page, ensure_ascii=False, default=plain_value)
    return config.template.read_text().replace("__DATA__", text)


def page_url(name):
    """Return the address of the review page of a clip on the local server (on this computer)."""
    return f"http://localhost:{config.server_port}/clip/{name}"
