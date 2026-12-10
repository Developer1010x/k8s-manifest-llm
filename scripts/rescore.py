"""Re-score every saved prediction with the current scorer (no model needed)."""

from __future__ import annotations

import json
from pathlib import Path

from k8sllm.score import score_examples, summarise

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    examples = {
        e["id"]: e
        for e in map(json.loads, (ROOT / "data/examples/eval.jsonl").read_text().splitlines())
    }
    for path in sorted((ROOT / "results").glob("*/predictions.jsonl")):
        old = [json.loads(line) for line in path.read_text().splitlines()]
        for r in old:
            if examples[r["id"]]["prompt"] != r["prompt"]:
                raise SystemExit(f"{path}: {r['id']} was generated from a different dataset")
        new = score_examples([examples[r["id"]] for r in old], [r["reply"] for r in old])
        summary_path = path.parent / "summary.json"
        config = json.loads(summary_path.read_text())["config"]
        summary = summarise(new) | {"config": config}
        path.write_text("".join(json.dumps(r) + "\n" for r in new))
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        changed = [n["id"] for o, n in zip(old, new, strict=True) if o["all"] != n["all"]]
        flips = sum(
            a["ok"] != b["ok"]
            for o, n in zip(old, new, strict=True)
            for a, b in zip(o["checks"], n["checks"], strict=True)
        )
        before, after = sum(r["all"] for r in old), sum(r["all"] for r in new)
        print(f"{path.parent.name}: all {before} -> {after}, checks changed {flips}, {changed}")


if __name__ == "__main__":
    main()
