"""Generate manifests for the evaluation set with one model configuration and score them.

Decoding is identical for every run: greedy (temperature 0), the same max_tokens, the same system
prompt and chat template. Only the model weights (base vs. base + LoRA adapter) and, for the
few-shot baseline, the two in-context examples differ.

    uv run python scripts/evaluate.py --run base-zeroshot
    uv run python scripts/evaluate.py --run base-fewshot --few-shot
    uv run python scripts/evaluate.py --run lora-r8 --adapter adapters/lora-r8
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_sampler

from k8sllm.prompt import build_messages
from k8sllm.resume import PartialReplies, fingerprint
from k8sllm.score import score_examples, summarise

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
MAX_TOKENS = 1024
FEW_SHOT_TASKS = ("Deployment+Service", "CronJob")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def few_shot_pairs() -> list[tuple[str, str]]:
    """Two fixed in-context examples taken from the *training* split (never from eval)."""
    train = load_jsonl(ROOT / "data" / "examples" / "train.jsonl")
    pairs = []
    for task in FEW_SHOT_TASKS:
        ex = next(e for e in train if e["task"] == task)
        pairs.append((ex["prompt"], ex["manifest"]))
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, help="name of the results/<run>/ directory")
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--revision", default=BASE_REVISION)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--few-shot", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first N (smoke)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-file", type=Path, default=ROOT / "data" / "examples" / "eval.jsonl")
    args = ap.parse_args()

    examples = load_jsonl(args.eval_file)
    if args.limit:
        # spread a smoke run across tasks rather than taking the first N of one kind
        step = max(1, len(examples) // args.limit)
        examples = examples[::step][: args.limit]
    revision = args.revision if args.model == BASE_MODEL else None
    model, tokenizer = load(args.model, adapter_path=args.adapter, revision=revision)
    shots = few_shot_pairs() if args.few_shot else None
    prompts = [
        tokenizer.apply_chat_template(
            build_messages(e["prompt"], shots), add_generation_prompt=True
        )
        for e in examples
    ]

    sampler = make_sampler(temp=0.0)
    mx.reset_peak_memory()
    key = fingerprint(
        args.model,
        revision,
        args.batch_size,
        MAX_TOKENS,
        [build_messages(e["prompt"], shots) for e in examples],
        *(sorted(Path(args.adapter).glob("adapter*")) if args.adapter else []),
    )
    out_dir = ROOT / "results" / args.run
    partial = PartialReplies(out_dir / "partial.jsonl", key)
    for i in range(0, len(prompts), args.batch_size):
        # One whole batch is the unit of resumption, so a resumed run pads identically.
        ids = [e["id"] for e in examples[i : i + args.batch_size]]
        if all(x in partial.rows for x in ids):
            continue
        chunk = prompts[i : i + args.batch_size]
        t0 = time.perf_counter()
        out = batch_generate(
            model, tokenizer, chunk, max_tokens=MAX_TOKENS, sampler=sampler, return_token_ids=True
        )
        per_reply = (time.perf_counter() - t0) / len(chunk)
        partial.add(
            {"id": x, "reply": text, "tokens": len(t), "seconds": per_reply}
            for x, text, t in zip(ids, out.texts, out.token_ids, strict=True)
        )
        print(f"generated {len(partial.rows)}/{len(prompts)}", flush=True)
    done = [partial.rows[e["id"]] for e in examples]

    records = score_examples(examples, [d["reply"] for d in done])
    summary = summarise(records)
    summary["config"] = {
        "run": args.run,
        "model": args.model,
        "revision": revision,
        "adapter": args.adapter,
        "few_shot": bool(args.few_shot),
        "n_examples": len(examples),
        "decoding": {"temperature": 0.0, "max_tokens": MAX_TOKENS},
        "generation_wall_seconds": round(sum(d["seconds"] for d in done), 1),
        "generated_tokens": sum(d["tokens"] for d in done),
        "hit_max_tokens": sum(d["tokens"] >= MAX_TOKENS for d in done),
        "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
    }
    with (out_dir / "predictions.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    partial.finish()
    o = summary["overall"]
    print(json.dumps({k: v["rate"] for k, v in o.items()}), summary["config"])


if __name__ == "__main__":
    main()
