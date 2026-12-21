"""The banking task, copied from iac-lp's mlops/common.py."""
from __future__ import annotations

import json
import re

LABELS = [
    "card_arrival",
    "lost_or_stolen_card",
    "exchange_rate",
    "transfer_not_received_by_recipient",
    "cash_withdrawal_charge",
    "pin_blocked",
    "top_up_failed",
    "request_refund",
    "change_pin",
    "declined_card_payment",
]

SYSTEM_PROMPT = (
    "You route customer messages for the support team of a bank. "
    "Reply with exactly one label from this list and nothing else:\n" + "\n".join(LABELS)
)

DEFAULT_SAMPLING = {"temperature": 0, "max_tokens": 16}


def to_label(answer):
    text = answer.lower()
    exact = re.sub(r"[^a-z_]", "", text.strip().split("\n")[0])
    if exact in LABELS:
        return exact
    found = [label for label in LABELS if re.search(rf"(?<![a-z_]){label}(?![a-z_])", text)]
    return found[0] if len(found) == 1 else "invalid"


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
