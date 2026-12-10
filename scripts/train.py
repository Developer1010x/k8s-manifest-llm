"""Restartable LoRA fine-tune with MLX-LM, recording losses, wall time and peak memory to JSON.

Uses MLX-LM's own training loop, LoRA conversion and dataset code; what it adds over the
`mlx_lm.lora` command is (a) a JSON record of every reported loss and (b) a full checkpoint
(adapter + optimiser + RNG state) every `steps_per_report` iterations. The stock
`--resume-adapter-file` restores only the weights: the optimiser, the learning-rate schedule and
the position in the data would all start again.

    uv run python scripts/train.py configs/lora-r8.yaml --model <path> --out results/train.json

Re-running the same command after an interruption continues from the last checkpoint.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
import types
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import yaml
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import lora
from mlx_lm.tuner import trainer
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.datasets import CacheDataset
from mlx_lm.tuner.utils import build_schedule, linear_to_lora_layers
from mlx_lm.utils import load, save_config

from k8sllm.resume import fingerprint


class Checkpointer(TrainingCallback):
    """Records every reported loss and saves everything needed to continue the run."""

    def __init__(self, path: Path, key: str, model, optimizer) -> None:
        self.path, self.key, self.model, self.optimizer = path, key, model, optimizer
        self.start = 0  # iterations completed by earlier sessions
        self.meta = {"train": [], "val": [], "wall": 0.0, "peak": 0.0, "sessions": 0}
        if path.exists():
            arrays, info = mx.load(str(path), return_metadata=True)
            if info["key"] != key:
                raise SystemExit(f"{path} is from a different config or dataset; remove it first")
            self.meta = json.loads(info["meta"])
            self.start = int(info["iteration"])
            parts: dict[str, list] = {"model": [], "opt": [], "rng": []}
            for k, v in arrays.items():
                part, name = k.split("/", 1)
                parts[part].append((name, v))
            model.load_weights(parts["model"], strict=False)
            optimizer.state = tree_unflatten(parts["opt"])
            # MLX cannot set its RNG key, but the key of seed(n) is n split into 32-bit halves.
            hi, lo = parts["rng"][0][1].tolist()
            mx.random.seed((hi << 32) | lo)
            print(f"resuming after iteration {self.start}", flush=True)
        self.meta["sessions"] += 1
        self.wall_before = self.meta["wall"]
        self.t0 = time.perf_counter()

    def on_train_loss_report(self, info: dict) -> None:
        it = info["iteration"] + self.start
        self.meta["train"].append(
            {
                "iteration": it,
                "train_loss": info["train_loss"],
                "learning_rate": info["learning_rate"],
                "target_tokens_per_second": info["tokens_per_second"],
            }
        )
        self.meta["wall"] = self.wall_before + time.perf_counter() - self.t0
        self.meta["peak"] = max(self.meta["peak"], info["peak_memory"])
        arrays = {f"model/{k}": v for k, v in tree_flatten(self.model.trainable_parameters())}
        arrays |= {f"opt/{k}": v for k, v in tree_flatten(self.optimizer.state)}
        arrays["rng/0"] = mx.random.state[0]
        tmp = self.path.with_suffix(".tmp.safetensors")
        meta = {"key": self.key, "iteration": str(it), "meta": json.dumps(self.meta)}
        mx.save_safetensors(str(tmp), arrays, metadata=meta)
        os.replace(tmp, self.path)  # atomic: a crash leaves the previous checkpoint intact

    def on_val_loss_report(self, info: dict) -> None:
        it = info["iteration"] + self.start
        self.meta["val"].append({"iteration": it, "val_loss": info["val_loss"]})


def batches_from(start: int):
    """MLX-LM's batch iterator, fast-forwarded past `start` training batches.

    Validation also draws from numpy's global RNG, so its state is restored afterwards; the
    training order is then the same whether or not the run was interrupted.
    """

    def iterate(*args, loop: bool = False, **kwargs):
        it = trainer.iterate_batches(*args, loop=loop, **kwargs)
        if loop:
            yield from itertools.islice(it, start, None)
        else:
            rng = np.random.get_state()
            try:
                yield from it
            finally:
                np.random.set_state(rng)

    return iterate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iters", type=int, help="stop after this many iterations (smoke runs)")
    ap.add_argument("--adapter-path", help="override the config (smoke runs)")
    cli = ap.parse_args()

    cfg = lora.CONFIG_DEFAULTS | yaml.load(cli.config.read_text(), lora.yaml_loader)
    if cli.iters is not None:
        cfg |= {"iters": cli.iters, "val_batches": 2, "steps_per_report": 2}
    if cli.adapter_path:
        cfg["adapter_path"] = cli.adapter_path
    cfg["model"] = cli.model
    args = types.SimpleNamespace(**cfg)
    if args.fine_tune_type != "lora" or args.optimizer != "adamw":
        raise SystemExit("this script supports fine_tune_type: lora with optimizer: adamw")

    np.random.seed(args.seed)
    model, tokenizer = load(args.model)
    train_set, valid_set, _ = lora.load_dataset(args, tokenizer)

    # Same sequence as mlx_lm.lora.train_model.
    mx.random.seed(args.seed)
    model.freeze()
    linear_to_lora_layers(model, args.num_layers, args.lora_parameters)
    base_params = sum(
        v.size for k, v in tree_flatten(model.parameters()) if not k.endswith(("lora_a", "lora_b"))
    )
    trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    lr = build_schedule(args.lr_schedule) if args.lr_schedule else args.learning_rate
    optimizer = optim.AdamW(learning_rate=lr)

    adapter_dir = Path(args.adapter_path)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    save_config(dict(cfg), adapter_dir / "adapter_config.json")
    identity = {k: v for k, v in cfg.items() if k != "iters"}
    data = Path(args.data)
    key = fingerprint(identity, data / "train.jsonl", data / "valid.jsonl")
    ck = Checkpointer(adapter_dir / "checkpoint.safetensors", key, model, optimizer)

    remaining = args.iters - ck.start
    if remaining > 0:
        mx.reset_peak_memory()
        ck.t0 = time.perf_counter()
        trainer.train(
            model=model,
            optimizer=optimizer,
            train_dataset=CacheDataset(train_set),
            val_dataset=CacheDataset(valid_set),
            args=trainer.TrainingArgs(
                batch_size=args.batch_size,
                iters=remaining,
                val_batches=args.val_batches,
                steps_per_report=args.steps_per_report,
                steps_per_eval=args.steps_per_eval,
                steps_per_save=args.save_every,
                adapter_file=adapter_dir / "adapters.safetensors",
                max_seq_length=args.max_seq_length,
                grad_checkpoint=args.grad_checkpoint,
            ),
            iterate_batches=batches_from(ck.start),
            training_callback=ck,
        )
    else:  # interrupted after the last checkpoint: (re)write the final adapter from it
        weights = dict(tree_flatten(model.trainable_parameters()))
        mx.save_safetensors(str(adapter_dir / "adapters.safetensors"), weights)

    m = ck.meta
    result = {
        "config": cli.config.name,
        "rank": args.lora_parameters["rank"],
        "iters": args.iters,
        "batch_size": args.batch_size,
        "train_examples": len(train_set),
        "valid_examples": len(valid_set),
        "trainable_params": trainable,
        "base_params": base_params,
        "trainable_pct": round(100 * trainable / base_params, 4),
        "sessions": m["sessions"],
        "wall_seconds": round(m["wall"], 1),
        "peak_memory_gb": round(m["peak"], 2),
        "final_train_loss": m["train"][-1]["train_loss"],
        "final_val_loss": m["val"][-1]["val_loss"],
        "train_curve": m["train"],
        "val_curve": m["val"],
    }
    cli.out.parent.mkdir(parents=True, exist_ok=True)
    cli.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("curve")}))


if __name__ == "__main__":
    main()
