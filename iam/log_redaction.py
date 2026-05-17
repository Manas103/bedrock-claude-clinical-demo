"""
Defense-in-depth redaction for prompt/response strings before they reach a log
sink (CloudWatch, stdout, file).

This is intentionally a small, dependency-free module. The primary mitigation
for PHI in logs should always be "do not log the body of an InvokeModel
request or response." This module exists for the cases where you *do* want
to log a snippet for debugging and want a belt to go with the suspenders.

Patterns are deliberately conservative: we'd rather over-redact a stray
9-digit number than let an SSN through. False positives in logs are
acceptable; false negatives on PHI are not.
"""

from __future__ import annotations

import re
from typing import Iterable, Pattern, Tuple

# Each pattern is anchored with explicit boundaries to avoid greedy matches
# inside larger tokens (e.g. we do not want to match the "8005551212" inside
# a JWT or hash). Anchors are word boundaries plus an explicit non-digit
# lookaround where the boundary alone is insufficient.

_SSN: Pattern[str] = re.compile(
    r"(?<!\d)(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?!\d)"
)

# US phone numbers in common shapes:
#   (555) 123-4567 / 555-123-4567 / 555.123.4567 / +1 555 123 4567 / 5551234567
# We require a separator OR a leading "+1" so we don't redact every 10-digit
# integer in the world. The 7-digit local-number-only form is intentionally
# NOT matched: too noisy and unlikely to be PHI on its own.
_PHONE: Pattern[str] = re.compile(
    r"(?<!\d)"
    r"(?:\+?1[\s\-.]?)?"
    r"(?:\(\d{3}\)\s?|\d{3}[\s\-.])"
    r"\d{3}[\s\-.]\d{4}"
    r"(?!\d)"
)

_EMAIL: Pattern[str] = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
)

# Medical Record Number. There is no national MRN format, but most EHRs use
# an alphanumeric token between 6 and 12 chars, frequently labeled inline
# ("MRN:" / "MRN " / "Medical Record Number"). We match the labeled form
# only, which keeps false positives low. If your EHR emits unlabeled MRNs,
# add a deployment-specific recognizer at the call site.
_MRN: Pattern[str] = re.compile(
    r"\b(?:MRN|Medical\s+Record\s+Number)\s*[:#]?\s*([A-Z0-9\-]{6,12})\b",
    re.IGNORECASE,
)

# DEA registration: two letters followed by 7 digits. The first letter is
# constrained by the DEA scheme (A, B, F, G, M, P, R, etc.) but in practice
# the two-letter + 7-digit shape with a labeled prefix is what we want to
# scrub. Unlabeled DEAs collide with too many other identifiers; require
# the "DEA" prefix.
_DEA: Pattern[str] = re.compile(
    r"\bDEA\s*[:#]?\s*([A-Z]{2}\d{7})\b",
    re.IGNORECASE,
)

# NPI: 10-digit national provider identifier, always labeled in clinical text.
_NPI: Pattern[str] = re.compile(
    r"\bNPI\s*[:#]?\s*(\d{10})\b",
    re.IGNORECASE,
)

# Ordering matters: redact the labeled forms (MRN, DEA, NPI) before the
# generic phone pattern, because an NPI's 10-digit run can look like a
# phone number to a sloppy regex.
_PATTERNS: Tuple[Tuple[str, Pattern[str]], ...] = (
    ("[REDACTED_MRN]", _MRN),
    ("[REDACTED_DEA]", _DEA),
    ("[REDACTED_NPI]", _NPI),
    ("[REDACTED_SSN]", _SSN),
    ("[REDACTED_EMAIL]", _EMAIL),
    ("[REDACTED_PHONE]", _PHONE),
)


def redact(text: str, patterns: Iterable[Tuple[str, Pattern[str]]] = _PATTERNS) -> str:
    """Return ``text`` with PHI-shaped substrings replaced by token markers.

    The labeled patterns (MRN, DEA, NPI) replace the entire match including
    the label so that downstream readers still know *what kind* of identifier
    was scrubbed without leaking the value.

    Parameters
    ----------
    text:
        Arbitrary string. ``None`` is rejected with TypeError; callers should
        coerce upstream.
    patterns:
        Iterable of ``(replacement, compiled_pattern)`` pairs. Defaults to the
        module-level pattern set. Pass your own to extend (e.g. add a
        deployment-specific MRN format).

    Returns
    -------
    str
        Redacted text. Idempotent: ``redact(redact(x)) == redact(x)``.
    """
    if not isinstance(text, str):
        raise TypeError(f"redact() expected str, got {type(text).__name__}")

    out = text
    for replacement, pat in patterns:
        out = pat.sub(replacement, out)
    return out


def redact_mapping(obj: object) -> object:
    """Recursively walk a JSON-shaped object and redact every string value.

    Useful when logging a request/response dict; you typically want
    ``json.dumps(redact_mapping(payload))`` rather than
    ``redact(json.dumps(payload))`` so that JSON structure stays intact and
    keys are not accidentally redacted.
    """
    if isinstance(obj, str):
        return redact(obj)
    if isinstance(obj, dict):
        return {k: redact_mapping(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_mapping(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(redact_mapping(v) for v in obj)
    return obj
