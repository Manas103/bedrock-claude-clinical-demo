"""Tests for iam.log_redaction.

The goal is not exhaustive PHI coverage - that's what a library like presidio
is for. The goal is to make sure each pattern catches its happy-path case and
that an unrelated string is left alone. If you change a regex, run these.
"""

from __future__ import annotations

import json

import pytest

from iam.log_redaction import redact, redact_mapping


# ---------------------------------------------------------------------------
# Happy-path: each pattern catches its target
# ---------------------------------------------------------------------------


def test_redacts_ssn():
    out = redact("Member SSN 123-45-6789 on file.")
    assert "123-45-6789" not in out
    assert "[REDACTED_SSN]" in out


def test_redacts_mrn_with_label():
    out = redact("Pulled chart for MRN: AB1234567")
    assert "AB1234567" not in out
    assert "[REDACTED_MRN]" in out


def test_redacts_phone_in_parens_format():
    out = redact("Call back at (689) 808-0542 after 3pm")
    assert "808-0542" not in out
    assert "[REDACTED_PHONE]" in out


def test_redacts_phone_with_dashes():
    out = redact("Reach the clinic at 555-867-5309 weekdays.")
    assert "555-867-5309" not in out
    assert "[REDACTED_PHONE]" in out


def test_redacts_email():
    out = redact("Forward to nurse-line@example-clinic.org for triage.")
    assert "nurse-line@example-clinic.org" not in out
    assert "[REDACTED_EMAIL]" in out


def test_redacts_dea_with_label():
    out = redact("Prescriber DEA AB1234567 on file.")
    assert "AB1234567" not in out
    assert "[REDACTED_DEA]" in out


def test_redacts_npi_with_label():
    out = redact("Provider NPI: 1234567890")
    assert "1234567890" not in out
    assert "[REDACTED_NPI]" in out


# ---------------------------------------------------------------------------
# No-op: clean strings must pass through unchanged
# ---------------------------------------------------------------------------


def test_clean_text_unchanged():
    clean = (
        "Patient reports a dry cough that started three weeks ago. "
        "Lisinopril 10mg once daily. Considering switch to losartan."
    )
    assert redact(clean) == clean


def test_does_not_match_bare_10_digit_run():
    # A bare 10-digit run with no separators and no label is too ambiguous to
    # redact; the regex should leave it alone. (If it were a real SSN it
    # would have dashes; if it were a phone it would have separators or a
    # +1 prefix; if it were an NPI it would be labeled.)
    text = "Order id 9876543210 logged."
    assert redact(text) == text


def test_idempotent():
    text = "SSN 123-45-6789 and email me@example.com"
    once = redact(text)
    twice = redact(once)
    assert once == twice


# ---------------------------------------------------------------------------
# redact_mapping: structural redaction of JSON-shaped objects
# ---------------------------------------------------------------------------


def test_redact_mapping_walks_nested_dict():
    payload = {
        "messages": [
            {"role": "user", "content": "SSN 123-45-6789 for verification"},
            {"role": "assistant", "content": "ok"},
        ],
        "metadata": {"caller_phone": "(555) 123-4567"},
    }
    out = redact_mapping(payload)
    serialized = json.dumps(out)
    assert "123-45-6789" not in serialized
    assert "(555) 123-4567" not in serialized
    assert "[REDACTED_SSN]" in serialized
    assert "[REDACTED_PHONE]" in serialized
    # Keys must not be mangled.
    assert "messages" in out
    assert out["messages"][1]["content"] == "ok"


def test_redact_mapping_preserves_non_string_scalars():
    payload = {"max_tokens": 1024, "temperature": 0.0, "stream": False}
    assert redact_mapping(payload) == payload


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_redact_rejects_non_string():
    with pytest.raises(TypeError):
        redact(12345)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Ordering: labeled identifiers redact before generic phone pattern eats them
# ---------------------------------------------------------------------------


def test_npi_label_takes_precedence_over_phone():
    # 1234567890 is a 10-digit run that could be misread as a US phone with
    # no separators; the labeled NPI pattern must win.
    out = redact("Provider NPI: 1234567890")
    assert "[REDACTED_NPI]" in out
    assert "[REDACTED_PHONE]" not in out
