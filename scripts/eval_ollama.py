"""Score the exported, quantised Ollama model with the same harness and prompt.

Sends the identical system + user messages to Ollama's /api/chat with temperature 0 and the same
max token budget, so the only difference from `lora-r8` is the serving stack and q4_K_M weights.

    uv run python scripts/eval_ollama.py --model k8s-manifest-qwen2.5-1.5b --run ollama-q4km
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

from k8sllm.prompt import build_messages
from k8sllm.resume import PartialReplies, fingerprint
from k8sllm.score import score_examples, summarise

ROOT = Path(__file__).resolve().parent.parent
MAX_TOKENS = 1024


def chat(host: str, model: str, prompt: str) -> tuple[str, int]:
    body = {
        "model": model,
        "messages": build_messages(prompt),
        "stream": False,
        "options": {"temperature": 0, "num_predict": MAX_TOKENS, "seed": 0},
    }
    req = urllib.request.Request(
        f"{host}/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        out = json.loads(resp.read())
    return out["message"]["content"], int(out.get("eval_count", 0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    path = ROOT / "data" / "examples" / "eval.jsonl"
    examples = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    if args.limit:
        examples = examples[: args.limit]
    # /api/tags gives the model digest, so replies from an older build are never reused.
    with urllib.request.urlopen(f"{args.host}/api/tags", timeout=30) as resp:
        models = {m["name"]: m["digest"] for m in json.loads(resp.read())["models"]}
    name = args.model if ":" in args.model else f"{args.model}:latest"
    if name not in models:
        raise SystemExit(f"{name} is not installed in Ollama")
    key = fingerprint(models[name], MAX_TOKENS, [build_messages(e["prompt"]) for e in examples])
    out = ROOT / "results" / args.run
    partial = PartialReplies(out / "partial.jsonl", key)
    for i, e in enumerate(examples, 1):
        if e["id"] not in partial.rows:
            t0 = time.perf_counter()
            text, n = chat(args.host, args.model, e["prompt"])
            secs = time.perf_counter() - t0
            partial.add([{"id": e["id"], "reply": text, "tokens": n, "seconds": secs}])
        if i % 16 == 0:
            print(f"generated {i}/{len(examples)}", flush=True)
    done = [partial.rows[e["id"]] for e in examples]

    records = score_examples(examples, [d["reply"] for d in done])
    summary = summarise(records)
    summary["config"] = {
        "run": args.run,
        "model": f"ollama:{args.model}",
        "adapter": None,
        "few_shot": False,
        "n_examples": len(examples),
        "decoding": {"temperature": 0.0, "max_tokens": MAX_TOKENS},
        "generation_wall_seconds": round(sum(d["seconds"] for d in done), 1),
        "generated_tokens": sum(d["tokens"] for d in done),
        "hit_max_tokens": sum(d["tokens"] >= MAX_TOKENS for d in done),
    }
    with (out / "predictions.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    partial.finish()
    print(json.dumps({k: v["rate"] for k, v in summary["overall"].items()}), summary["config"])


if __name__ == "__main__":
    main()
