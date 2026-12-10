"""Thin wrapper around the ``kubeconform`` binary, validating offline against vendored schemas.

Flags used (checked against ``kubeconform -h``, v0.8.0):

* ``-strict``                 reject properties not in the schema (catches invented fields)
* ``-kubernetes-version``     pin the API surface (schemas in ``schemas/<ver>-standalone-strict``)
* ``-schema-location``        a local Go template, so no network access is ever needed
* ``-output json -verbose``   machine-readable result for *every* resource, valid ones included
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

K8S_VERSION = "1.33.0"
SCHEMA_DIR = Path(__file__).resolve().parent.parent / "schemas"
SCHEMA_TEMPLATE = str(
    SCHEMA_DIR
    / "{{.NormalizedKubernetesVersion}}-standalone{{.StrictSuffix}}"
    / "{{.ResourceKind}}{{.KindSuffix}}.json"
)
BAD = {"statusInvalid", "statusError"}


def available() -> bool:
    return shutil.which("kubeconform") is not None


def validate_many(manifests: dict[str, str]) -> dict[str, dict]:
    """Validate several YAML strings in one kubeconform call.

    Returns ``{key: {"ok": bool, "errors": [str, ...]}}``. A manifest passes only if it contains at
    least one resource and every resource is valid (an empty reply is a failure, not a pass).
    """
    if not available():
        raise RuntimeError("kubeconform not found on PATH (brew install kubeconform)")
    with tempfile.TemporaryDirectory() as tmp:
        files: dict[str, str] = {}
        for i, (key, text) in enumerate(manifests.items()):
            path = Path(tmp) / f"m{i:05d}.yaml"
            path.write_text(text)
            files[str(path)] = key
        proc = subprocess.run(
            [
                "kubeconform",
                "-strict",
                "-kubernetes-version",
                K8S_VERSION,
                "-schema-location",
                SCHEMA_TEMPLATE,
                "-output",
                "json",
                "-verbose",
                tmp,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        try:
            report = json.loads(proc.stdout)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"kubeconform produced no JSON: {proc.stderr[:500]}") from e
    out = {key: {"ok": False, "errors": [], "valid": 0} for key in manifests}
    for res in report.get("resources") or []:
        key = files.get(res.get("filename"))
        if key is None:
            continue
        if res.get("status") == "statusValid":
            out[key]["valid"] += 1
        elif res.get("status") in BAD:
            msg = res.get("msg", "").replace(
                f"file://{SCHEMA_DIR}/", ""
            )  # no local paths in results
            out[key]["errors"].append(f"{res.get('kind') or '?'}: {msg}")
    for v in out.values():
        v["ok"] = v["valid"] > 0 and not v["errors"]
    return out


def validate(text: str) -> dict:
    return validate_many({"x": text})["x"]
