"""Construct argument vectors for matched local llama.cpp runs."""

from pathlib import Path

PROFILES = ("baseline", "ccd")


def launch_args(
    profile: str,
    model: Path,
    *,
    binary: str = "llama-server",
    draft: Path | None = None,
    port: int = 8080,
    context: int = 98304,
    gpu_layers: int = 99,
) -> list[str]:
    """Compare the original range-based plan with a physical-core mask."""
    if profile not in PROFILES:
        raise ValueError("unknown CPU profile")
    if not 1 <= port <= 65535 or context < 256 or gpu_layers < 0:
        raise ValueError("expected a valid port, context >= 256 and GPU layers >= 0")
    args = [
        binary, "-m", str(model), "-a", "local-model",
        "--host", "127.0.0.1", "--port", str(port), "--offline", "--no-ui",
        "-c", str(context), "-np", "4", "--kv-unified", "-ngl", str(gpu_layers),
        "-b", "1024", "-ub", "256", "--flash-attn", "on",
        "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
        "--cpu-strict", "1", "--cpu-strict-batch", "1",
        "--poll", "100", "--poll-batch", "1",
    ]
    # The runtime combines overlapping ranges and masks, so select only one.
    if profile == "ccd":
        args.extend(["-t", "8", "-tb", "12", "--cpu-mask", "0x5555",
                     "--cpu-mask-batch", "0xFFFF"])
    else:
        args.extend(["-t", "6", "-tb", "8", "--cpu-range", "0-7",
                     "--cpu-range-batch", "0-7"])
    if draft is not None:
        args.extend([
            "-md", str(draft), "--spec-type", "draft-dflash",
            "--spec-draft-type-k", "q8_0", "--spec-draft-type-v", "q8_0",
            "--spec-draft-n-max", "16", "--spec-draft-p-min", "0.20",
            "--spec-draft-n-ubatch", "128", "-ngld", str(gpu_layers),
            "--spec-draft-threads", "4", "--spec-draft-cpu-strict", "1",
            "--spec-draft-cpu-strict-batch", "1", "--spec-draft-backend-sampling",
        ])
        if profile == "ccd":
            args.extend(["--spec-draft-cpu-mask", "0x5555",
                         "--spec-draft-cpu-mask-batch", "0x5555"])
        else:
            args.extend(["--spec-draft-cpu-range", "0-7"])
    return args
