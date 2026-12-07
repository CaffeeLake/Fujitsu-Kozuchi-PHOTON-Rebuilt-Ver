"""Compare CPU reading accuracy with Qwen-Instruct prompts and a matching PHOTON bundle.

Run manually with a llama-simple executable built from the same llama.cpp revision
as the PHOTON worker. Each JSONL row records one diagnostic case. An incorrect
answer is reported as a score and does not fail the command.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bundle import inspect
from converter import DEFAULT_WORKER, digest


def reading_cases():
    for count in (0, 3, 42):
        for position, offset, expected in (
            ("start", 0, "517"), ("middle", count // 2, "284"), ("end", count, "936"),
        ):
            rows = [
                f"Record {i}: the clerk inspected a shelf and found all supplies in order."
                for i in range(count)
            ]
            rows.insert(offset, f"The access code for the green locker is {expected}.")
            prompt = (
                "<|im_start|>user\n" + "\n".join(rows)
                + "\nWhat is the access code for the green locker? Reply with only the three digits."
                + "<|im_end|>\n<|im_start|>assistant\n"
            )
            yield count, position if count else "only", expected, prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path, help="Original Qwen-Instruct GGUF")
    parser.add_argument("bundle", type=Path, help="PHOTON bundle made from the same GGUF")
    parser.add_argument("--llama-simple", required=True, type=Path)
    parser.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
    parser.add_argument("--bundle-cache", type=Path, default=Path(".photon/bundles"))
    args = parser.parse_args()

    with args.bundle.open("rb") as stream:
        header, _, _ = inspect(stream)
    source_sha = digest(args.gguf)
    if source_sha != header["runtime"]["hierarchy"]["source_sha256"]:
        parser.error("baseline GGUF SHA-256 differs from the bundled source")

    baseline = [args.llama_simple.resolve(), "-m", args.gguf, "-ngl", "0", "-n", "8"]
    hiergen = [
        sys.executable, ROOT / "converter.py", "--worker", args.worker, "run", args.bundle,
        "--bundle-cache", args.bundle_cache, "--device", "cpu", "--max-tokens", "8",
    ]
    for count, position, expected, prompt in reading_cases():
        echoed = subprocess.run(
            [*baseline, prompt], stdout=subprocess.PIPE, text=True, check=True, timeout=180,
        ).stdout
        if not echoed.startswith(prompt):
            raise ValueError("llama-simple did not echo the full Qwen-Instruct prompt")
        baseline_answer = echoed[len(prompt):].strip()
        result = json.loads(subprocess.run(
            hiergen, input=prompt, stdout=subprocess.PIPE, text=True, check=True, timeout=180,
        ).stdout)
        print(json.dumps({
            "records": count, "position": position, "expected": expected, "prompt": prompt,
            "source_sha256": source_sha, "prompt_tokens": result["prompt_tokens"],
            "chunks": result["prefill_chunks"], "baseline": baseline_answer, "hiergen": result["text"],
            "baseline_exact": baseline_answer == expected, "hiergen_exact": result["text"].strip() == expected,
        }), flush=True)


if __name__ == "__main__":
    main()
