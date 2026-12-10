"""Post-hoc failure analysis from the saved predictions: results/analysis.json.

Splits the synthetic held-out prompts by whether they word a namespace or storage class obliquely
("It should live in qa", "Provision it from local-path": neither says what the value is), and
counts which checks fail. Nothing here feeds back into training or checkpoint choice.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"
OBLIQUE = {
    "should live in X": ("namespace", "t should live in"),
    "the whole lot belongs in X": ("namespace", "The whole lot belongs in"),
    "under the X ns": ("namespace", "nder the"),
    "provision it from X": ("storage_class", "rovision it from"),
}
UNSTATED = ("t should live in", "The whole lot belongs in", "rovision it from")


def load(run: str) -> dict[str, dict]:
    lines = (RES / run / "predictions.jsonl").read_text().splitlines()
    return {r["id"]: r for r in map(json.loads, lines)}


def tally(flags) -> str:
    flags = list(flags)
    return f"{sum(flags)}/{len(flags)}"


def main() -> None:
    runs = {p.parent.name: load(p.parent.name) for p in sorted(RES.glob("*/predictions.jsonl"))}
    out: dict[str, dict] = {}
    for name, rows in runs.items():
        synthetic = [r for r in rows.values() if r["subset"] == "synthetic"]
        oblique = [r for r in synthetic if any(u in r["prompt"] for u in UNSTATED)]
        plain = [r for r in synthetic if not any(u in r["prompt"] for u in UNSTATED)]
        failed = [r for r in rows.values() if not r["all"]]
        out[name] = {
            "all_pass_oblique_synthetic": tally(r["all"] for r in oblique),
            "all_pass_plain_synthetic": tally(r["all"] for r in plain),
            "all_pass_ood": tally(r["all"] for r in rows.values() if r["subset"] == "ood"),
            "check_pass_by_wording": {
                label: tally(
                    c["ok"]
                    for r in synthetic
                    if needle in r["prompt"]
                    for c in r["checks"]
                    if c["check"] == check
                )
                for label, (check, needle) in OBLIQUE.items()
            },
            "failures_only_namespace_or_storage_class": tally(
                r["kubeconform"]
                and {c["check"] for c in r["checks"] if not c["ok"]}
                <= {"namespace", "storage_class"}
                for r in failed
            ),
            "failures_with_unquoted_bool_or_number": tally(
                any("got boolean" in e or "got number" in e for e in r["kubeconform_errors"])
                for r in failed
            ),
            "failing_checks_by_prompt": dict(
                Counter(
                    c for r in failed for c in {x["check"] for x in r["checks"] if not x["ok"]}
                ).most_common()
            ),
        }
    base = runs.get("base-zeroshot", {})
    for name, rows in runs.items():
        if base and name != "base-zeroshot":
            out[name]["vs_zeroshot"] = {
                "fixed": sum(rows[i]["all"] and not base[i]["all"] for i in base),
                "broken": sum(base[i]["all"] and not rows[i]["all"] for i in base),
            }
    (RES / "analysis.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
