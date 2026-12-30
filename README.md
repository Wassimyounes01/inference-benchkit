# Inference Benchkit

**Check whether a faster local model configuration still produces the same answers.** Compare llama.cpp CPU profiles across repeated prompts, down to generated token IDs, exact text and stop reasons.

[Quick start](#quick-start) · [Read a result](#read-a-result) · [CPU profiles](#cpu-profiles) · [Run a comparison](#run-a-comparison) · [Custom cases](#custom-cases)

## Did the model get faster or just answer differently?

A trial setting produces 55 tokens per second instead of 50. That is a 10% increase in the fictional demo. If one reply now ends early or returns a different sequence of tokens, investigate the mismatch before treating it as an equivalent speedup.

- **Evaluate a draft model** — Compare a regular run with one that uses a smaller model to suggest tokens. Check both speed and output agreement.
- **Recheck a configuration change** — Repeat the same tasks with both profiles. Inspect inconsistent runs before changing the settings used by everyone.

> [!TIP]
> Run `python -m inference_benchkit demo`. Read `parity` alongside `median_delta_percent` in the resulting report.

The demo uses fixed numbers. Measuring your computer requires compatible local models, an inference server and your own test cases.

## Check whether a faster model keeps returning the wrong label

Timing two assistants on a few classification requests can show that one runs faster. Identical responses can still be wrong if both models misunderstand the same example.

**Worked example** — Create a test case that expects `RETURN` for a customer sending a parcel back. In a synthetic trial, let both configurations produce `EXCHANGE` on every repeat with identical token IDs and stop reasons. The parity check should pass because the replies agree. Inspect `correct_cases` for each configuration. Both should report zero.

**What you gain** — A team can ask two separate questions before switching settings. Did the output change, and did the old answer deserve to be preserved?

**When to keep it simple** — For free-form writing, exact text equality is often too strict. Add human review for meaning and tone.

[Compare related tools](../../../genesis-suite/blob/codex/initial-release/TOOLS.md) · [Test against your current workflow](../../../genesis-suite/blob/codex/initial-release/WORKFLOWS.md)

## Quick start

Use **Python 3.10+** from the repository root. The offline demo and launch preview need only the standard library. Neither starts a server.

```sh
python -m inference_benchkit demo
python -m inference_benchkit plan ccd --model model.gguf --draft draft.gguf
```

The demo uses **synthetic data** to show how a comparison works. The rates are fixed inputs, so they tell you nothing about the speed of your machine.

| Demo output | Value | Meaning |
| --- | ---: | --- |
| Baseline median | 50 tokens/s | Simulated original profile |
| Candidate median | 55 tokens/s | Simulated second profile |
| `median_delta_percent` | **+10%** | Change in median decode rate |
| `parity` | **`true`** | Both cases matched across all repeats |
| `verdict` | `faster` | The candidate passed the output check and exceeded the speed threshold |

The `plan` command prints the server arguments as a JSON array. Run `python -m pip install .` to add the `inference-benchkit` command, or use the module directly. Run the offline tests with `python -m unittest discover -s tests -v`.

## Read a result

1. **Check output parity.** A difference in token IDs, exact text or stop reason on any repeat produces `parity_failed`, even if the candidate is quicker. Whitespace matters. Inspect `mismatches` across the runs and `unstable_cases` within each run.
2. **Check correctness.** Identical answers can both be wrong. A case counts toward `correct_cases` only when every repeat matches the expected answer after trimming surrounding whitespace. Check `limit_hits` for incomplete generations.
3. **Compare speed.** The report shows median and peak server-reported decode rates across all samples. With parity intact, a median gain or loss of at least 2% produces `faster` or `slower`. Smaller changes produce `within_threshold`.

The 2% cutoff is a heuristic. **Decode speed excludes model loading, prompt processing and network latency.** The `compare` command exits with `1` for failed parity. Invalid inputs and transport errors return `2`.

## CPU profiles

The profiles change **both CPU affinity and thread counts**. The CCD profile assumes logical CPUs 0–15 belong to one eight-core chiplet with consecutive sibling pairs. Check your CPU numbering before using it.

| Profile | Decode threads | Batch threads | Decode affinity | Batch affinity |
| --- | ---: | ---: | --- | --- |
| `baseline` | 6 | 8 | Logical CPUs 0–7 | Logical CPUs 0–7 |
| `ccd` | 8 | 12 | Mask `0x5555` | Mask `0xFFFF` |

Both profiles use four slots, a unified Q8 KV cache and a loopback listener. Neither enables dynamic n-gram lookup. The defaults target a large GPU. Match `--context` and `--gpu-layers` across both runs, adjusting them to fit your hardware. For optional DFlash decoding, add the same compatible `--draft draft.gguf` to both launches.

## Run a comparison

Supply a **local GGUF model** and a compatible `llama-server` executable. The launch flags target llama.cpp build b13468. Use `--binary` to choose a server executable. Its native `/completion` endpoint needs `return_tokens`, `stop_type` and `timings.predicted_per_second` support.

Keep the same model, build, test environment and request settings. Each `measure` command needs a fresh report filename. The default port is 8080. Use the same `--port` on `serve` and `measure` when changing it.

**1. Start the baseline in terminal A.** Wait for the server to finish loading.

```sh
python -m inference_benchkit serve baseline --model model.gguf --context 8192
```

**2. Collect the baseline in terminal B.**

```sh
python -m inference_benchkit measure --repeat 3 --out baseline.report.json
```

**3. Switch profiles in terminal A.** Stop the baseline with Ctrl+C. Start the candidate and wait until it is ready.

```sh
python -m inference_benchkit serve ccd --model model.gguf --context 8192
```

**4. Measure and compare in terminal B.**

```sh
python -m inference_benchkit measure --repeat 3 --out candidate.report.json
python -m inference_benchkit compare baseline.report.json candidate.report.json
```

**Already running a compatible server?** Use `measure` separately for each of your own configurations, then compare the reports. The tool checks the case content, order, repeat count and request options. Record your launch commands separately because the tool cannot verify how an existing server started.

## Custom cases

The [bundled cases](inference_benchkit/cases.json) are short smoke tests. For representative comparisons, pass `--cases suite.json` to both measurements. Use a UTF-8 JSON array with unique, anonymous IDs and an expected answer for each prompt.

```json
[
  {"id": "sum", "prompt": "Reply with one number. What is 17 + 25?", "expected": "42"}
]
```

Use longer continuations to measure sustained decoding. Set `--predict` for the maximum generated tokens per case (default 64). Use at least two repeats. Requests use raw completion prompts, temperature zero and a fixed seed.

**Keep reports private** when the inputs are sensitive. Reports include case IDs, fingerprints, scores and timing data.

See [third-party attribution](inference_benchkit/NOTICE) and the [upstream Apache 2.0 license](inference_benchkit/Apache-2.0.txt). Models and inference runtimes have their own terms.
