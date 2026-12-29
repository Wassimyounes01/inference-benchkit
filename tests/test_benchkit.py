import contextlib
import io
import json
import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from inference_benchkit.__main__ import main
from inference_benchkit.benchmark import compare, complete, measure
from inference_benchkit.profiles import launch_args

CASES = [{"id": "one", "prompt": "What is 12 plus 9?", "expected": "21"}]


def reply(rate=80, text="21", tokens=(23, 21)):
    return {
        "tokens": list(tokens),
        "content": text,
        "stop_type": "eos",
        "timings": {"predicted_per_second": rate},
    }


def record(*samples):
    responses = iter(samples or [reply(), reply()])
    return measure(CASES, lambda payload: next(responses))


class LaunchTests(unittest.TestCase):
    def test_compatible_baseline_without_draft(self):
        args = launch_args("baseline", Path("path with spaces/model.gguf"), context=4096)
        self.assertIn(str(Path("path with spaces/model.gguf")), args)
        self.assertEqual(args[args.index("-c") + 1], "4096")
        self.assertEqual(args[args.index("--cpu-range") + 1], "0-7")
        self.assertNotIn("--cpu-mask", args)
        self.assertNotIn("--spec-type", args)

    def test_pure_affinity_avoids_overlapping_ranges_and_dynamic_cache(self):
        args = launch_args("ccd", Path("model.gguf"), draft=Path("draft.gguf"))
        for flag, value in (("-t", "8"), ("-tb", "12"), ("--cpu-mask", "0x5555"),
                            ("--cpu-mask-batch", "0xFFFF"), ("--spec-type", "draft-dflash"),
                            ("--spec-draft-cpu-mask-batch", "0x5555")):
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertFalse(any("cpu-range" in arg for arg in args))
        self.assertNotIn("--lookup-cache-dynamic", args)

    def test_invalid_settings(self):
        for kwargs in ({"port": 0}, {"port": 65536}, {"context": 0}, {"gpu_layers": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                launch_args("baseline", Path("model.gguf"), **kwargs)

    @patch("inference_benchkit.__main__.subprocess.run")
    def test_serve_uses_argument_vector(self, run):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a b.gguf"
            path.touch()
            run.return_value.returncode = 0
            self.assertEqual(main(["serve", "baseline", "--model", str(path)]), 0)
            run.assert_called_once_with(launch_args("baseline", path))


class ComparisonTests(unittest.TestCase):
    def test_median_and_exact_match(self):
        result = compare(record(), record(reply(84), reply(108)))
        self.assertTrue(result["parity"])
        self.assertEqual(result["candidate"]["median_tokens_per_second"], 96)
        self.assertEqual(result["median_delta_percent"], 20)
        self.assertEqual(result["verdict"], "faster")

    def test_distinct_token_ids_fail_even_with_identical_text(self):
        changed = reply(120, tokens=(1001,))
        result = compare(record(), record(changed, changed))
        self.assertEqual(result["verdict"], "parity_failed")
        self.assertEqual(result["mismatches"], ["one"])
        self.assertEqual(result["candidate"]["correct_cases"], 1)

    def test_unstable_baseline_and_unstable_candidate(self):
        mixed = record(reply(), reply(text="21 "))
        for first, second in ((mixed, record()), (record(), mixed)):
            self.assertFalse(compare(first, second)["parity"])

    def test_limit_and_correctness_are_visible(self):
        limited = dict(reply(text="2"), stop_type="limit")
        result = compare(record(), record(limited, limited))
        self.assertEqual(result["candidate"]["limit_hits"], 2)
        self.assertEqual(result["candidate"]["correct_cases"], 0)

    def test_mismatched_options_and_partial_runs(self):
        valid = record()
        altered = deepcopy(valid)
        altered["rows"]["one"].pop()
        for other in (altered, dict(valid, synthetic=True),
                      measure(CASES, lambda payload: reply(), predict=100)):
            with self.assertRaises(ValueError):
                compare(valid, other)

    def test_require_finite_rate_and_tokens(self):
        for bad in (reply(0), reply(-1), reply(math.nan), reply(math.inf),
                    reply(tokens=()), reply(tokens=(False,)), {}, []):
            with self.subTest(sample=bad), self.assertRaises(ValueError):
                record(bad, bad)

    def test_reject_duplicate_cases_before_sampling(self):
        with self.assertRaises(ValueError):
            measure(CASES * 2, lambda payload: self.fail("unexpected call"))

    @patch("inference_benchkit.benchmark.http.client.HTTPConnection")
    def test_native_completion_contract_and_privacy(self, connection):
        client = connection.return_value
        response = client.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps(reply(text="private reply")).encode()
        report = measure(CASES, lambda payload: complete(8080, payload))
        self.assertEqual(client.close.call_count, 2)
        self.assertNotIn("private reply", json.dumps(report))
        self.assertNotIn(CASES[0]["prompt"], json.dumps(report))
        self.assertEqual(client.request.call_args.args, ("POST", "/completion"))
        body = json.loads(client.request.call_args.kwargs["body"])
        self.assertTrue(body["return_tokens"])
        self.assertEqual(body["temperature"], 0)
        self.assertFalse(body["cache_prompt"])

    @patch("inference_benchkit.benchmark.http.client.HTTPConnection")
    def test_no_redirect_or_partial_result(self, connection):
        client = connection.return_value
        client.getresponse.return_value.status = 301
        with self.assertRaisesRegex(ValueError, "301"):
            complete(8080, {})
        client.close.assert_called_once()

    @patch("inference_benchkit.__main__.complete")
    def test_cli_round_trip_and_nonzero_mismatch(self, request):
        with tempfile.TemporaryDirectory() as folder:
            base = str(Path(folder) / "base.json")
            other = str(Path(folder) / "other.json")
            request.return_value = reply()
            self.assertEqual(main(["measure", "--out", base]), 0)
            request.return_value = reply(tokens=(99,))
            self.assertEqual(main(["measure", "--out", other]), 0)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["compare", base, other]), 1)
            self.assertFalse(json.loads(output.getvalue())["parity"])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["measure", "--out", base])


if __name__ == "__main__":
    unittest.main()
