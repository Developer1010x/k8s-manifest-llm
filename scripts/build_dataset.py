"""Build the train/valid/test files.

data/mlx/{train,valid}.jsonl      MLX-LM chat format (system + user + assistant target)
data/examples/{train,valid,test}.jsonl  full records: prompt, spec, reference manifest, templates
data/examples/eval.jsonl          the evaluation set = synthetic held-out test + hand-written OOD
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

from k8sllm.generator import TASKS, generate
from k8sllm.prompt import training_record
from k8sllm.render import render

ROOT = Path(__file__).resolve().parent.parent


def load_ood(path: Path) -> list[dict]:
    items = yaml.safe_load(path.read_text())
    for it in items:
        it["manifest"] = render(it["spec"])
        it["split"] = "ood"
        it["templates"] = []
    return items


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-task-train", type=int, default=160)
    ap.add_argument("--per-task-valid", type=int, default=8)
    ap.add_argument("--per-task-test", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "data")
    args = ap.parse_args()

    n = len(TASKS)
    train = generate("train", n * args.per_task_train, args.seed)
    valid = generate(
        "valid", n * args.per_task_valid, args.seed, exclude={e["prompt"] for e in train}
    )
    test = generate("test", n * args.per_task_test, args.seed)
    ood = load_ood(args.out / "ood.yaml")

    for name, rows in [("train", train), ("valid", valid), ("test", test)]:
        write_jsonl(args.out / "examples" / f"{name}.jsonl", rows)
    write_jsonl(args.out / "examples" / "eval.jsonl", test + ood)
    for name, rows in [("train", train), ("valid", valid)]:
        write_jsonl(
            args.out / "mlx" / f"{name}.jsonl",
            [training_record(e["prompt"], e["manifest"]) for e in rows],
        )

    print(f"train={len(train)} valid={len(valid)} test={len(test)} ood={len(ood)}")
    print("eval tasks:", dict(Counter(e["task"] for e in test + ood)))


if __name__ == "__main__":
    main()
