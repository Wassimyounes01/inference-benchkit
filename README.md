# Inference Benchkit

Compare two CPU scheduling profiles for a local llama.cpp server. Measure decode throughput, check exact token sequences across repeated runs, and count tasks that match a reference answer. A faster result with divergent outputs fails the comparison.

## Try it offline

Python 3.10 or newer is the only runtime dependency for the comparison tools. Run from the repository root.

```sh
python -m inference_benchkit demo
python -m inference_benchkit plan ccd --model model.gguf --draft draft.gguf
python -m unittest discover -s tests -v
```

The demo compares two synthetic cases at fixed rates of 50 and 55 tokens per second. It emits `"synthetic": true`, a 10% delta and matching outputs. The plan prints a JSON argument vector without launching a process. For an installed CLI, run `python -m pip install .` and use `inference-benchkit`.

## Run a matched comparison

Supply a local GGUF file and a compatible `llama-server` executable. The profile flags target the llama.cpp b13468 command line. Use `--binary` to select the executable. The native `/completion` endpoint must support `return_tokens`, `stop_type` and `timings.predicted_per_second`.

| Profile | Decode threads | Batch threads | Decode affinity | Batch affinity |
| --- | ---: | ---: | --- | --- |
| `baseline` | 6 | 8 | Logical CPUs 0–7 | Logical CPUs 0–7 |
| `ccd` | 8 | 12 | Mask `0x5555` | Mask `0xFFFF` |

The CCD plan assumes logical CPUs 0–15 form one eight-core chiplet with consecutive sibling pairs. Check the numbering on your machine first. The comparison changes affinity **and** thread counts. Both plans use four slots, unified Q8 KV cache and a loopback listener. Defaults target a large GPU. Set the same `--context` and `--gpu-layers` on both launches to fit your machine. Add the same optional `--draft draft.gguf` to both commands to use a model-compatible DFlash draft. Both profiles exclude dynamic n-gram lookup.

1. Start the baseline in one terminal and wait for the server to finish loading.

   ```sh
   python -m inference_benchkit serve baseline --model model.gguf --context 8192
   ```

2. In a second terminal, collect the baseline.

   ```sh
   python -m inference_benchkit measure --repeat 3 --out baseline.report.json
   ```

3. Stop the first server with Ctrl+C. Start the other profile with matching options.

   ```sh
   python -m inference_benchkit serve ccd --model model.gguf --context 8192
   ```

4. Collect the candidate in the second terminal and compare.

   ```sh
   python -m inference_benchkit measure --repeat 3 --out candidate.report.json
   python -m inference_benchkit compare baseline.report.json candidate.report.json
   ```

Use a fresh output filename for each run. Both `serve` and `measure` accept `--port` (default 8080). To benchmark an existing compatible server on a different CPU topology, run `measure` separately for each of your own server configurations.

## Reading a result

- **Parity** requires identical generated token IDs, exact text and stop reason on every repeat of every case across both runs. Whitespace changes count. The CLI exits 1 for a mismatch and 2 for invalid input or transport errors.
- **Correctness** counts a case only when every repeat matches the expected answer after trimming surrounding whitespace. Review this score and `limit_hits` independently. Identical outputs can still be wrong or incomplete.
- **Throughput** uses the median and peak of the server-reported decode rates across all samples. When parity passes, a median change of at least 2% in either direction yields `faster` or `slower`. Smaller changes yield `within_threshold`. The threshold is a heuristic. Model loading, prompt processing and network latency fall outside this measurement.
- **Reproducibility** depends on using the same model, runtime build and test environment. The tool checks case content, order, repeat count and request options. It cannot check which launch command started an existing server.

The bundled cases are short smoke tests. For representative measurements, provide a UTF-8 JSON array like [cases.json](inference_benchkit/cases.json) with `--cases suite.json` and set `--predict` to the maximum generated tokens (default 64). Use longer continuations and keep each case ID unique and anonymous. The tool sends raw completion prompts at temperature zero with a fixed seed. Reports include case IDs, fingerprints, scores and timing data. Treat reports as local artifacts, especially when using private test cases.

See [third-party attribution](inference_benchkit/NOTICE).
