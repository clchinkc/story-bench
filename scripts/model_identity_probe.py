"""Ask whether two GGUF checkpoints are behaviourally the same model.

`w1`'s GGUF header says `general.name = "W1 Final"`, but a behavioural probe does not reproduce the
stage-B run it is named after: stage-B's trained policy names the attribute and collapses length, and
the checkpoint does neither. That question decides whether a checkpoint is a usable starting point or
an unnamed near-copy of the base model, and metadata cannot settle it — the file claims the name either
way.

The test is a controlled generation comparison, not a judgement. Same openings, same prompt, same seed,
one model resident at a time. Two properties make it sharp:

    determinism   llama.cpp sampling is a function of the seed and the logits, so one model served twice
                  returns byte-identical text. Pass an arm twice and its own pair is the negative
                  control: a mismatch there indicts the probe, not the models.
    detection     a LoRA that moved the weights returns different text at the same seed. A checkpoint
                  that returns the base model's text has not moved — and a checkpoint that differs from
                  base proves the protocol can see a difference at all, which is the positive control.

Reading the matrix:

    1.00 on a same-model pair        the probe is sound
    1.00 between two different files the two files are the same model
    well below 1.00 between two files the two files are different models

    python scripts/model_identity_probe.py \
      --sheet "../../Obsidian-note/📤-OUTPUT/blind-read-pairs-v10-w1-2026-12-07.md" \
      --arm base=Qwen3.5-4B-Q4_K_M.gguf \
      --arm base-again=Qwen3.5-4B-Q4_K_M.gguf \
      --arm w1=qwen35-4b-w1-Q4_K_M.gguf \
      --arm v10=voice-zh-v10-Q4_K_M.gguf \
      --out results/model-identity-2026-12-09.json

It reads a sheet for its openings and writes one JSON; it prints the similarity matrix and decides
nothing.
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

MODELS_DIR = Path("~/models/gguf")

# The blind read's own instruction, so the probe measures the protocol the product uses.
PROMPT = (
    "續寫這個場景。\n\n{opening}\n\n只寫兩句。保持同一個聲音、同一個時刻；不要總結，不要另起場景，"
    "不要解釋這段文字的意思。"
)
GENERATION = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 160}

SERVER_WAIT_SECONDS = 120
DEFAULT_PORT = 8791
OPENING = re.compile(r"^\*opening:\*\s*(.*)$", re.MULTILINE)


class ProbeError(Exception):
    """The probe cannot run without deciding something the caller did not."""


def openings_from(sheet: Path) -> list[str]:
    """Every distinct opening in a blind-read sheet, in first-seen order.

    Distinct, because a sheet pairs one opening against itself only by accident and the probe compares
    models, not items: the same opening counted twice would weight one scene twice in the mean.
    """
    seen: set[str] = set()
    ordered: list[str] = []
    for text in OPENING.findall(sheet.read_text(encoding="utf-8")):
        text = text.strip()
        if text and text not in seen:
            seen.add(text)
            ordered.append(text)
    if not ordered:
        raise ProbeError(f"no '*opening:*' lines in {sheet}")
    return ordered


def healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=5) as response:
            return json.loads(response.read().decode()).get("status") == "ok"
    except (OSError, ValueError, urllib.error.URLError):
        return False


@contextlib.contextmanager
def serving(model_file: Path, port: int):
    """One model resident at a time, on one port, stopped on the way out.

    Sequential rather than concurrent because three 4B checkpoints at once is 8 GB for a probe that
    gains nothing from overlap, and a half-evicted model would read as a behavioural difference.
    """
    binary = shutil.which("llama-server")
    if binary is None:
        raise ProbeError("llama-server is not on PATH — install it with: brew install llama.cpp")
    if not model_file.exists():
        raise ProbeError(f"model file missing: {model_file}")
    url = f"http://127.0.0.1:{port}"
    if healthy(url):
        raise ProbeError(f"{url} already answers — refusing to guess which model it is serving")
    process = subprocess.Popen(
        [binary, "-m", str(model_file), "--port", str(port), "-c", "4096", "-ngl", "99", "--no-webui"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
    )
    try:
        for _ in range(SERVER_WAIT_SECONDS):
            time.sleep(1)
            if healthy(url):
                break
        else:
            raise ProbeError(f"{model_file.name} did not answer on {url} within {SERVER_WAIT_SECONDS}s")
        yield url
    finally:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=20)


def generate(url: str, model_name: str, opening: str, seed: int) -> str:
    body = {
        "model": model_name,
        "messages": [{"role": "user", "content": PROMPT.format(opening=opening)}],
        **GENERATION,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        f"{url}/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        payload = json.loads(response.read().decode())
    return payload["choices"][0]["message"]["content"].strip()


def similarity(left: list[str], right: list[str]) -> dict:
    """How much two arms' text agrees, item by item.

    Exact equality is the load-bearing number: at a fixed seed the only way two runs of the same model
    differ is a nondeterminism in the stack. The character ratio is reported beside it because a
    genuinely different checkpoint that happens to share a phrase should not read as agreement.
    """
    identical = sum(a == b for a, b in zip(left, right, strict=True))
    ratios = [difflib.SequenceMatcher(None, a, b).ratio() for a, b in zip(left, right, strict=True)]
    return {
        "identical": identical,
        "items": len(left),
        "mean_ratio": round(sum(ratios) / len(ratios), 4) if ratios else 0.0,
        "per_item_ratio": [round(r, 4) for r in ratios],
    }


def matrix(arms: dict[str, list[str]]) -> dict:
    names = list(arms)
    return {
        f"{left} vs {right}": similarity(arms[left], arms[right])
        for index, left in enumerate(names)
        for right in names[index + 1:]
    }


def report(arms: dict[str, list[str]], table: dict) -> None:
    print(f"{'pair':<28}{'identical':>12}{'mean ratio':>13}")
    for pair, row in table.items():
        print(f"{pair:<28}{row['identical']:>7}/{row['items']:<4}{row['mean_ratio']:>13.4f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheet", required=True, help="a blind-read sheet to take openings from")
    parser.add_argument("--arm", action="append", required=True, metavar="NAME=FILE",
                        help="a checkpoint to sample; repeat, and repeat one to serve it twice")
    parser.add_argument("--out", required=True, help="where the JSON record goes")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)

    arms: list[tuple[str, Path]] = []
    for spec in args.arm:
        name, _, filename = spec.partition("=")
        if not name or not filename:
            parser.error(f"--arm needs NAME=FILE, got {spec!r}")
        arms.append((name, (MODELS_DIR / filename).expanduser()))
    if len(arms) < 2:
        parser.error("--arm needs at least two entries; one arm has nothing to compare against")

    openings = openings_from(Path(args.sheet))
    samples: dict[str, list[str]] = {}
    for name, model_file in arms:
        print(f"sampling {name} from {model_file.name} over {len(openings)} openings", flush=True)
        with serving(model_file, args.port) as url:
            samples[name] = [
                generate(url, model_file.name, opening, seed=index)
                for index, opening in enumerate(openings)
            ]

    table = matrix(samples)
    report(samples, table)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "sheet": str(args.sheet),
        "generation": GENERATION,
        "prompt": PROMPT,
        "arms": {name: str(path) for name, path in arms},
        "openings": openings,
        "samples": samples,
        "matrix": table,
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
