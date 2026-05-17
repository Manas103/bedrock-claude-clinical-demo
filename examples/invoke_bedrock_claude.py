"""
Runnable example: invoke Claude 3.5 Sonnet on AWS Bedrock to extract a
four-section SOAP note from a synthetic pharmacist-call transcript.

Run:
    python examples/invoke_bedrock_claude.py \
        --transcript examples/synthetic_transcript.txt

Requires AWS credentials with `bedrock:InvokeModel` on
`anthropic.claude-3-5-sonnet-*` in either us-east-1 or us-west-2.
If credentials are not configured, the script will explain what it
would have done rather than crashing with a stack trace.

This file is documentation-grade: it is meant to be read end-to-end and
copied into a real codebase, not used as-is in production.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

# Allow `import iam.log_redaction` when run from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from iam.log_redaction import redact, redact_mapping  # noqa: E402

# Bedrock-side model id. Note: this differs from the Anthropic-direct id;
# Bedrock uses an inference-profile-style suffix.
MODEL_ID = "anthropic.claude-3-5-sonnet-20241022-v2:0"
DEFAULT_REGION = "us-east-1"

# Anthropic's messages API version on Bedrock. This is required and is *not*
# the same as the model id. AWS docs use the literal string below.
ANTHROPIC_VERSION_BEDROCK = "bedrock-2023-05-31"

# Tool schema: forces Claude to emit a four-section SOAP object. Using
# tool-use here (as opposed to "please return JSON") gets us a stronger
# guarantee that the response will parse, because the model is fine-tuned
# to comply with tool schemas.
SOAP_TOOL = {
    "name": "record_soap_note",
    "description": (
        "Record a four-section SOAP note extracted from a clinical call "
        "transcript. Each section is a list of short, factual statements. "
        "If a section has no content in the transcript, return an empty list "
        "rather than inventing facts."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "subjective": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "What the patient reported: symptoms, adherence problems, "
                    "side effects, lifestyle factors. Verbatim-ish."
                ),
            },
            "objective": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Measurable facts: vitals, lab values, medications, "
                    "dosages, frequencies. Include units."
                ),
            },
            "assessment": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Clinical reasoning about medication-related problems. "
                    "Stay grounded in the transcript; do not diagnose."
                ),
            },
            "plan": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Next actions: dose adjustments, follow-up, prescriber "
                    "outreach, patient education. Be precise about who does "
                    "what."
                ),
            },
        },
        "required": ["subjective", "objective", "assessment", "plan"],
    },
}

SYSTEM_PROMPT = (
    "You are a clinical documentation assistant for a medication-management "
    "team. Convert pharmacist-call transcripts into a four-section SOAP note "
    "using the `record_soap_note` tool. Be conservative: if the transcript "
    "is ambiguous, prefer an empty section over a fabricated fact."
)


logger = logging.getLogger("bedrock_claude_demo")


def build_request_body(transcript: str) -> dict[str, Any]:
    """Construct the InvokeModel body for Claude 3.5 Sonnet on Bedrock."""
    return {
        "anthropic_version": ANTHROPIC_VERSION_BEDROCK,
        "max_tokens": 1024,
        "system": SYSTEM_PROMPT,
        "tools": [SOAP_TOOL],
        "tool_choice": {"type": "tool", "name": "record_soap_note"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Extract a SOAP note from the following transcript. "
                            "Use the record_soap_note tool.\n\n"
                            "<transcript>\n"
                            f"{transcript}\n"
                            "</transcript>"
                        ),
                    }
                ],
            }
        ],
    }


def parse_soap_from_response(response_body: dict[str, Any]) -> dict[str, list[str]]:
    """Pull the tool_use block out of a Bedrock/Anthropic response.

    Raises ValueError if no tool_use block is present.
    """
    for block in response_body.get("content", []):
        if block.get("type") == "tool_use" and block.get("name") == "record_soap_note":
            return block["input"]
    raise ValueError("no record_soap_note tool_use block in response")


def invoke(transcript: str, region: str = DEFAULT_REGION) -> dict[str, list[str]]:
    """Invoke Bedrock and return the parsed SOAP dict.

    Imports boto3 lazily so the script can give a helpful message when the
    SDK isn't installed instead of crashing on the import line.
    """
    try:
        import boto3
        from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError
    except ImportError as exc:
        raise SystemExit(
            "boto3 is not installed. `pip install boto3` and try again."
        ) from exc

    client = boto3.client("bedrock-runtime", region_name=region)
    body = build_request_body(transcript)

    # We log a *redacted* preview of the request body. In a real deployment
    # the primary mitigation is "do not log the body at all"; this is the
    # belt-and-suspenders defense.
    logger.info("invoking bedrock model=%s region=%s", MODEL_ID, region)
    logger.debug("request preview: %s", json.dumps(redact_mapping(body))[:500])

    try:
        resp = client.invoke_model(
            modelId=MODEL_ID,
            body=json.dumps(body).encode("utf-8"),
            contentType="application/json",
            accept="application/json",
        )
    except NoCredentialsError as exc:
        raise SystemExit(
            "AWS credentials not configured. Set AWS_PROFILE or use an IAM "
            "role with bedrock:InvokeModel on the Claude 3.5 Sonnet model."
        ) from exc
    except (ClientError, BotoCoreError) as exc:
        raise SystemExit(f"Bedrock invocation failed: {exc}") from exc

    response_body = json.loads(resp["body"].read())
    return parse_soap_from_response(response_body)


def _has_aws_credentials() -> bool:
    """Cheap check before we even import boto3.

    Returns True if any of the standard credential providers are present.
    Does NOT validate them; an expired token will still pass.
    """
    if os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SECRET_ACCESS_KEY"):
        return True
    if os.environ.get("AWS_PROFILE"):
        return True
    if os.environ.get("AWS_WEB_IDENTITY_TOKEN_FILE"):
        return True
    # ~/.aws/credentials
    home = Path.home()
    if (home / ".aws" / "credentials").exists():
        return True
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transcript",
        required=True,
        type=Path,
        help="Path to a synthetic transcript file.",
    )
    parser.add_argument(
        "--region",
        default=DEFAULT_REGION,
        help=f"AWS region for Bedrock (default: {DEFAULT_REGION})",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging (logs are redacted).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    if not args.transcript.exists():
        print(f"transcript file not found: {args.transcript}", file=sys.stderr)
        return 2

    transcript = args.transcript.read_text(encoding="utf-8")

    # Demonstrate the redaction helper on the input. In a real pipeline you
    # would redact before any logging call, not before the API call (the
    # model needs the real text to extract from). This is just so the demo
    # output shows what the redaction looks like.
    preview = redact(transcript[:200])
    logger.info("transcript preview (redacted): %s", preview)

    if not _has_aws_credentials():
        print(
            "[dry-run] AWS credentials not configured.\n"
            "         If they were, this script would POST the following "
            "request body to Bedrock InvokeModel:\n"
        )
        print(json.dumps(build_request_body(transcript), indent=2))
        print(
            "\n[dry-run] Expected response: a tool_use block named "
            "`record_soap_note` with four list-valued keys "
            "(subjective, objective, assessment, plan)."
        )
        return 0

    soap = invoke(transcript, region=args.region)
    print(json.dumps(soap, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
