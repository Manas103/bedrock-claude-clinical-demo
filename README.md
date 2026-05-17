# bedrock-claude-clinical-demo

A documentation-grade walkthrough of invoking Claude 3.5 Sonnet via AWS Bedrock for a clinical-extraction workload, with the HIPAA-aware infrastructure patterns I'd actually want around it before any real PHI got near the system. The synthetic transcript in this repo is fictional; nothing here has touched a real patient record, and nothing here is production-ready. It's a reference companion to a real build, aimed at engineers evaluating Bedrock against the direct Anthropic API for HIPAA-covered workloads.

## What this is

I built this while working on a SOAP-note extraction pipeline and wanted somewhere to consolidate the infra answers I kept re-deriving: *which* Bedrock model id, *what* IAM policy, *how* to log invocations without leaking PHI to CloudWatch, *when* to put Lambda in front of it. The companion `examples/invoke_bedrock_claude.py` is the one-file boto3 invocation I wish I'd had on day one. The rest of this README is the rationale.

## Why Bedrock over the direct Anthropic API for HIPAA-covered workloads

If you're operating as a HIPAA Business Associate or a Covered Entity, the gating question is whether the LLM provider will sign a BAA covering your inference traffic. AWS lists Bedrock as a HIPAA-eligible service, which means Bedrock invocations fall under the AWS BAA you (presumably) already have for the rest of your AWS footprint. Anthropic has historically been more cautious about signing direct BAAs through their first-party API; in practice, the cleanest path to a BAA over Claude-family models has been "consume them through Bedrock." That alone is usually enough to settle the architecture question for a clinical workload. See the AWS HIPAA-eligible-services list at `https://aws.amazon.com/compliance/hipaa-eligible-services-reference/` and Anthropic's note on Bedrock at `https://docs.anthropic.com/en/api/claude-on-amazon-bedrock`.

The secondary reasons reinforce the BAA argument. IAM-native auth replaces static API keys, so credentials rotate with your existing role-assumption story instead of living in a separate secrets manager. CloudWatch is the default sink, which is convenient because you're probably already wired up for it and have an ops story around retention and access. You get region selection (most Claude-family models are in `us-east-1` and `us-west-2`), which matters if you've made data-residency commitments to a customer. None of this is impossible against the direct API, but each of those things is "free" on the Bedrock path and "another integration" off it. The price you pay is that the Bedrock-side model id (`anthropic.claude-3-5-sonnet-20241022-v2:0`) and request envelope differ subtly from the direct-API forms, so client code is not 1:1 portable.

## Architecture

```mermaid
flowchart LR
  subgraph Client
    A[App / Service]
  end

  subgraph IAM
    R[IAM Role<br/>AssumeRole]
  end

  subgraph AWS["AWS account (HIPAA BAA-eligible)"]
    direction LR
    B[Bedrock<br/>InvokeModel]
    M[(Claude 3.5 Sonnet<br/>anthropic.claude-3-5-sonnet-20241022-v2:0)]
    L[Lambda async wrapper]
    Q[(SQS queue)]
    D[(DLQ)]
    H[Response handler<br/>+ schema validator]
    CW[CloudWatch Logs<br/>with redaction filter]
  end

  A -- sync --> R --> B --> M
  M --> H --> A
  H -- redacted preview --> CW

  A -- batch --> Q --> L --> B
  L -- failed --> D
```

There are two paths. The sync path is what you want for live transcripts where the caller is blocked waiting for the SOAP note. The async path is what you want for overnight batch backfills or anywhere your throughput exceeds what a single synchronous caller can usefully wait for; Lambda handles the fan-out, SQS provides the buffering, and a dead-letter queue catches the requests that exhausted their retries. Both paths hit the same `InvokeModel` action, and both paths log only redacted previews to CloudWatch.

## Least-privilege IAM policy

The full policy lives at `iam/least-privilege-policy.json`. The shape:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "InvokeClaude35SonnetOnly",
      "Effect": "Allow",
      "Action": [
        "bedrock:InvokeModel",
        "bedrock:InvokeModelWithResponseStream"
      ],
      "Resource": [
        "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-5-sonnet-20241022-v2:0",
        "arn:aws:bedrock:us-west-2::foundation-model/anthropic.claude-3-5-sonnet-20241022-v2:0"
      ]
    },
    {
      "Sid": "WriteScopedLogStream",
      "Effect": "Allow",
      "Action": ["logs:CreateLogStream", "logs:PutLogEvents"],
      "Resource": "arn:aws:logs:*:*:log-group:/clinical/bedrock-invoke/*:log-stream:*"
    },
    {
      "Sid": "DenyAllOtherFoundationModels",
      "Effect": "Deny",
      "Action": ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
      "NotResource": [
        "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-5-sonnet-20241022-v2:0",
        "arn:aws:bedrock:us-west-2::foundation-model/anthropic.claude-3-5-sonnet-20241022-v2:0"
      ]
    }
  ]
}
```

Three statements, each doing one job. `InvokeClaude35SonnetOnly` allows invocation of one specific model in two regions; nothing else. `WriteScopedLogStream` lets the principal write to the dedicated log group for this workload and only that log group; you do not want a runtime credential that can scribble into arbitrary CloudWatch streams. `DenyAllOtherFoundationModels` is the belt to the first statement's suspenders: an explicit deny on every foundation model that isn't on the allow-list, so that a future operator who broadens `bedrock:InvokeModel` on a different role cannot accidentally route traffic to a model that isn't on your BAA. Explicit deny beats explicit allow in IAM evaluation, which makes this pattern useful for defense in depth against future configuration drift. See the InvokeModel API reference at `https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InvokeModel.html`.

## Prompt and response log redaction

The first rule is "don't log the body." If you can debug from request ids, latencies, and HTTP status codes, do that. The reason redaction exists in this repo at all is that during early development you almost always need to see a snippet of an actual request or response to diagnose a malformed-tool-use bug, and you want that snippet to be safe even if a teammate misconfigures their log destination.

```python
from iam.log_redaction import redact, redact_mapping

logger.info("transcript preview: %s", redact(transcript[:200]))
logger.debug("request body: %s", json.dumps(redact_mapping(request_body))[:500])
```

`redact()` runs a small set of conservative regex patterns covering SSN, US phone formats (with separators or a +1 prefix), email, MRN (label-anchored), DEA registration (label-anchored), and NPI (label-anchored). The labeled patterns scrub the *entire* match including the label, so a downstream reader still knows that something was redacted but not what. `redact_mapping()` walks a JSON-shaped object and applies `redact()` to every string value while leaving keys and non-string scalars alone; this is what you want when the thing you're about to log is a dict, because it preserves structure and avoids accidentally turning `"max_tokens": 1024` into something unparseable.

This module is *not* a substitute for a real PHI-redaction library. Presidio is the obvious upgrade once you've got more than a handful of identifier formats to worry about. It also is not a substitute for the upstream "don't log the body" rule. It exists as a final filter so that a defense-in-depth chain has something at the end of it.

## Lambda async wrapper

For batch workloads where the caller doesn't need to block, the shape I reach for is SQS → Lambda → Bedrock with a DLQ on the Lambda. Skeleton:

```python
import json, os, time
import boto3
from botocore.exceptions import ClientError

bedrock = boto3.client("bedrock-runtime", region_name=os.environ["AWS_REGION"])
MODEL_ID = "anthropic.claude-3-5-sonnet-20241022-v2:0"
MAX_ATTEMPTS = 4

def _invoke_with_backoff(body: bytes) -> dict:
    for attempt in range(MAX_ATTEMPTS):
        try:
            resp = bedrock.invoke_model(
                modelId=MODEL_ID,
                body=body,
                contentType="application/json",
                accept="application/json",
            )
            return json.loads(resp["body"].read())
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in {"ThrottlingException", "ModelStreamErrorException"} and attempt < MAX_ATTEMPTS - 1:
                time.sleep(2 ** attempt)
                continue
            raise

def handler(event, _context):
    # SQS batch event: process each record; partial failures go back to the queue.
    failures = []
    for record in event["Records"]:
        try:
            payload = json.loads(record["body"])
            response = _invoke_with_backoff(json.dumps(payload).encode("utf-8"))
            # ... persist response via a separate (also least-privilege) IAM role ...
        except Exception:
            failures.append({"itemIdentifier": record["messageId"]})
    return {"batchItemFailures": failures}
```

Two design notes. First, the retry loop only retries on the AWS error codes that are actually transient (`ThrottlingException`, `ModelStreamErrorException`); a `ValidationException` from a malformed request should fail immediately and head to the DLQ, because retrying it just burns money. Second, the `batchItemFailures` return shape is what tells Lambda to keep only the failed records on the queue instead of the whole batch; this requires the function's event source mapping to have `ReportBatchItemFailures` enabled. See `https://docs.aws.amazon.com/lambda/latest/dg/with-sqs.html`.

Sync vs async: use sync (direct `InvokeModel` from your service) when a human is on the other end of the call waiting for the SOAP note. Use async (this Lambda) when you're processing yesterday's call log overnight or when your peak throughput exceeds what your service can usefully block on.

## Runnable example

```
python examples/invoke_bedrock_claude.py --transcript examples/synthetic_transcript.txt
```

With AWS credentials configured for a role that has the policy above, the script will POST the request body to Bedrock and print the extracted SOAP JSON. Without credentials, it falls back to a dry-run mode that prints the request body that *would* have been sent, which is useful for code review and for staring at the tool-use schema until it makes sense.

## Limitations and out of scope

This repo is documentation. It is not a deployable pipeline.

- VPC endpoints for Bedrock private connectivity are mentioned in the architecture but not implemented. In a real deployment, you'd front Bedrock with an interface VPC endpoint so traffic doesn't traverse the public internet.
- KMS customer-managed-key configuration for the CloudWatch log group is out of scope. Real deployments should encrypt logs with a CMK and restrict `kms:Decrypt` to a small set of principals.
- No real PHI is handled and none should be. The transcript in `examples/` is synthetic.
- The redaction module is defense in depth, not the primary control. Never log a raw InvokeModel body in production.
- No production hardening (timeouts tuned to your latency budget, structured logging with correlation ids, metric emission, circuit breakers) is in this repo.

## References

- AWS HIPAA-eligible services: `https://aws.amazon.com/compliance/hipaa-eligible-services-reference/`
- Anthropic's note on Claude via Amazon Bedrock: `https://docs.anthropic.com/en/api/claude-on-amazon-bedrock`
- Bedrock InvokeModel API reference: `https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InvokeModel.html`
- Lambda with SQS (batch item failures): `https://docs.aws.amazon.com/lambda/latest/dg/with-sqs.html`
