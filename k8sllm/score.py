"""Turn raw model replies into per-example check results and aggregate pass rates."""

from __future__ import annotations

from collections import defaultdict

import yaml

from k8sllm import kubeconform
from k8sllm.prompt import extract_yaml
from k8sllm.render import render
from k8sllm.spec_match import match


def parse_docs(text: str) -> tuple[bool, list]:
    """(parsed_ok, documents). Parsing succeeds if the YAML loads into >= 1 mapping documents."""
    try:
        docs = [d for d in yaml.safe_load_all(text) if d is not None]
    except (yaml.YAMLError, ValueError):  # ValueError: e.g. an impossible date
        return False, []
    return bool(docs) and all(isinstance(d, dict) for d in docs), docs


def score_examples(examples: list[dict], replies: list[str]) -> list[dict]:
    """Score each reply against its example's spec. Kubeconform runs once for the whole batch."""
    texts = [extract_yaml(r) for r in replies]
    kc = kubeconform.validate_many({str(i): t for i, t in enumerate(texts)})
    records = []
    for i, (ex, reply, text) in enumerate(zip(examples, replies, texts, strict=True)):
        parsed, docs = parse_docs(text)
        checks = match(docs if parsed else [], ex["spec"])
        spec_checks = [c for c in checks if c["category"] == "spec"]
        bp_checks = [c for c in checks if c["category"] == "bp"]
        spec_ok = all(c["ok"] for c in spec_checks)
        bp_ok = all(c["ok"] for c in bp_checks) if bp_checks else None
        reference = [d for d in yaml.safe_load_all(render(ex["spec"]))]
        records.append(
            {
                "id": ex["id"],
                "task": ex["task"],
                "subset": "ood" if ex["id"].startswith("ood") else "synthetic",
                "prompt": ex["prompt"],
                "reply": reply,
                "fenced": "```" in reply,
                "parse": parsed,
                "kubeconform": kc[str(i)]["ok"],
                "kubeconform_errors": kc[str(i)]["errors"][:5],
                "spec": spec_ok,
                "bp": bp_ok,
                "all": parsed and kc[str(i)]["ok"] and spec_ok and bp_ok is not False,
                "identical_to_reference": parsed and docs == reference,
                "checks": checks,
            }
        )
    return records


def _rate(n: int, d: int) -> dict:
    return {"n": n, "of": d, "rate": round(n / d, 4) if d else None}


def summarise(records: list[dict]) -> dict:
    """Pass rates per gate, per check, per task and per subset, with exact counts."""

    def gates(rs: list[dict]) -> dict:
        with_bp = [r for r in rs if r["bp"] is not None]
        return {
            "parse": _rate(sum(r["parse"] for r in rs), len(rs)),
            "kubeconform": _rate(sum(r["kubeconform"] for r in rs), len(rs)),
            "spec": _rate(sum(r["spec"] for r in rs), len(rs)),
            "bp": _rate(sum(bool(r["bp"]) for r in with_bp), len(with_bp)),
            "all": _rate(sum(r["all"] for r in rs), len(rs)),
            "identical_to_reference": _rate(sum(r["identical_to_reference"] for r in rs), len(rs)),
        }

    per_check: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        for c in r["checks"]:
            per_check[f"{c['category']}:{c['check']}"].append(c["ok"])
    by_task: dict[str, list[dict]] = defaultdict(list)
    by_subset: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_task[r["task"]].append(r)
        by_subset[r["subset"]].append(r)
    return {
        "overall": gates(records),
        "subsets": {k: gates(v) for k, v in sorted(by_subset.items())},
        "tasks": {k: gates(v) for k, v in sorted(by_task.items())},
        "checks": {k: _rate(sum(v), len(v)) for k, v in sorted(per_check.items())},
        "fenced_replies": _rate(sum(r["fenced"] for r in records), len(records)),
    }
