"""Measure native completion responses and compare run receipts."""

import hashlib
import http.client
import json
import math
import re
from statistics import median

MAX_REPLY = 8 * 1024 * 1024


def digest(data):
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def complete(port, payload):
    """Call the native loopback API directly, without proxies or redirects."""
    if not 1 <= port <= 65535:
        raise ValueError("invalid port")
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        client.request("POST", "/completion", body=json.dumps(payload),
                       headers={"Content-Type": "application/json"})
        response = client.getresponse()
        if response.status != 200:
            raise ValueError(f"completion failed with HTTP {response.status}")
        body = response.read(MAX_REPLY + 1)
        if len(body) > MAX_REPLY:
            raise ValueError("completion exceeded the response limit")
        return json.loads(body)
    finally:
        client.close()


def valid_rate(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def sample(reply, expected):
    if not isinstance(reply, dict):
        raise ValueError("expected an object from /completion")
    tokens = reply.get("tokens")
    if not isinstance(tokens, list) or not tokens or any(
        type(token) is not int or token < 0 for token in tokens
    ):
        raise ValueError("expected raw token IDs from return_tokens")
    content = reply.get("content")
    stop = reply.get("stop_type")
    if not isinstance(content, str) or stop not in ("eos", "limit", "word"):
        raise ValueError("expected a completed response with a stop reason")
    timings = reply.get("timings")
    if not isinstance(timings, dict) or not valid_rate(timings.get("predicted_per_second")):
        raise ValueError("missing or invalid decode rate")
    return {
        "output_hash": digest([tokens, content, stop]),
        "correct": content.strip() == expected.strip(),
        "tokens_per_second": timings["predicted_per_second"],
        "hit_limit": stop == "limit",
    }


def measure(cases, request, *, repeat=2, predict=64, synthetic=False):
    if not isinstance(cases, list) or not cases:
        raise ValueError("expected a nonempty JSON array of cases")
    if type(repeat) is not int or repeat < 2 or type(predict) is not int or predict < 1:
        raise ValueError("use at least two repeats and a positive token limit")
    rows = {}
    for case in cases:
        if not isinstance(case, dict) or any(
            not isinstance(case.get(key), str) or not case[key].strip()
            for key in ("id", "prompt", "expected")
        ):
            raise ValueError("each case requires nonempty id, prompt and expected strings")
        if case["id"] in rows:
            raise ValueError("duplicate case ID")
        rows[case["id"]] = []

    options = {
        "n_predict": predict, "temperature": 0, "seed": 42,
        "cache_prompt": False, "return_tokens": True, "stream": False,
    }
    for _ in range(repeat):
        for case in cases:
            reply = request({**options, "prompt": case["prompt"]})
            rows[case["id"]].append(sample(reply, case["expected"]))
    return {
        "version": 1,
        "synthetic": synthetic,
        "suite_hash": digest([cases, options]),
        "repeat": repeat,
        "rows": rows,
    }


def validate(report):
    if not isinstance(report, dict) or report.get("version") != 1:
        raise ValueError("unknown report format")
    rows = report.get("rows")
    repeat = report.get("repeat")
    if type(repeat) is not int or repeat < 2 or type(report.get("synthetic")) is not bool:
        raise ValueError("invalid report metadata")
    if not re.fullmatch("[a-f0-9]{64}", str(report.get("suite_hash"))):
        raise ValueError("invalid suite fingerprint")
    if not isinstance(rows, dict) or not rows:
        raise ValueError("report has no cases")
    for samples in rows.values():
        if not isinstance(samples, list) or len(samples) != repeat:
            raise ValueError("incomplete report")
        for item in samples:
            if (not isinstance(item, dict)
                    or not re.fullmatch("[a-f0-9]{64}", str(item.get("output_hash")))
                    or type(item.get("correct")) is not bool
                    or type(item.get("hit_limit")) is not bool
                    or not valid_rate(item.get("tokens_per_second"))):
                raise ValueError("invalid sample")


def summarize(rows):
    samples = [item for case in rows.values() for item in case]
    rates = [item["tokens_per_second"] for item in samples]
    return {
        "correct_cases": sum(all(s["correct"] for s in case) for case in rows.values()),
        "median_tokens_per_second": median(rates),
        "peak_tokens_per_second": max(rates),
        "limit_hits": sum(s["hit_limit"] for s in samples),
        "unstable_cases": [
            name for name, case in rows.items() if len({s["output_hash"] for s in case}) > 1
        ],
    }


def compare(baseline, candidate):
    for report in (baseline, candidate):
        validate(report)
    for field in ("synthetic", "suite_hash", "repeat"):
        if baseline[field] != candidate[field]:
            raise ValueError(f"run mismatch in {field}")
    left = baseline["rows"]
    right = candidate["rows"]
    if left.keys() != right.keys():
        raise ValueError("different case IDs")
    mismatches = [
        name for name in left
        if len({s["output_hash"] for s in left[name] + right[name]}) != 1
    ]
    before = summarize(left)
    after = summarize(right)
    change = 100 * (after["median_tokens_per_second"] / before["median_tokens_per_second"] - 1)
    if mismatches:
        verdict = "parity_failed"
    elif change >= 2:
        verdict = "faster"
    elif change <= -2:
        verdict = "slower"
    else:
        verdict = "within_threshold"
    return {
        "synthetic": baseline["synthetic"],
        "cases": len(left),
        "repeat": baseline["repeat"],
        "baseline": before,
        "candidate": after,
        "parity": not mismatches,
        "mismatches": mismatches,
        "median_delta_percent": round(change, 2),
        "verdict": verdict,
    }
