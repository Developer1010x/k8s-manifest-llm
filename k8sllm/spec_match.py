"""Mechanical spec matching: does a parsed manifest contain what the request asked for?

For every requested resource we locate the output document of the same kind (preferring the
requested name) and check each requested property independently. Checks are deliberately
*semantic*, not textual: ``cpu: "1"`` equals ``1000m``, a label selector can use any key as long as
it selects the requested app, a container command can be split across ``command`` and ``args``.

Two categories are produced:

* ``spec`` - a value the user asked for (image, replicas, port, schedule, ...);
* ``bp``   - a best-practice block the user asked for (resources, probes, security context,
  labels) is structurally complete.
"""

from __future__ import annotations

import re
import shlex
from typing import Any

_QTY = re.compile(r"^([0-9.]+)([a-zA-Z]*)$")
_SUFFIX = {
    "": 1,
    "m": 1e-3,
    "k": 1e3,
    "M": 1e6,
    "G": 1e9,
    "T": 1e12,
    "Ki": 2**10,
    "Mi": 2**20,
    "Gi": 2**30,
    "Ti": 2**40,
}


def parse_quantity(value: Any) -> float | None:
    """Parse a Kubernetes resource quantity ("500m", "1", "1Gi", 2) to a float; None if invalid."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if not isinstance(value, str):
        return None
    m = _QTY.match(value.strip())
    if not m or m.group(2) not in _SUFFIX:
        return None
    try:
        return float(m.group(1)) * _SUFFIX[m.group(2)]
    except ValueError:
        return None


def qty_equal(a: Any, b: Any) -> bool:
    qa, qb = parse_quantity(a), parse_quantity(b)
    return qa is not None and qb is not None and abs(qa - qb) < 1e-9 * max(1.0, abs(qb))


def _get(d: Any, *path, default=None):
    for p in path:
        if isinstance(d, dict):
            d = d.get(p)
        elif isinstance(d, list) and isinstance(p, int) and -len(d) <= p < len(d):
            d = d[p]
        else:
            return default
        if d is None:
            return default
    return d


def _as_list(x) -> list:
    return x if isinstance(x, list) else []


def _str_eq(a: Any, b: Any) -> bool:
    return a is not None and str(a).strip() == str(b).strip()


def pod_spec(doc: dict) -> dict:
    if doc.get("kind") == "CronJob":
        path = ("spec", "jobTemplate", "spec", "template", "spec")
    else:
        path = ("spec", "template", "spec")
    spec = _get(doc, *path)
    return spec if isinstance(spec, dict) else {}


def containers(doc: dict) -> list[dict]:
    return [c for c in _as_list(pod_spec(doc).get("containers")) if isinstance(c, dict)]


def _selector_values(sel: Any) -> list:
    """Values of a label selector, whether written as matchLabels or as a plain map."""
    if not isinstance(sel, dict):
        return []
    ml = sel.get("matchLabels") if isinstance(sel.get("matchLabels"), dict) else sel
    return [str(v) for v in ml.values() if not isinstance(v, dict | list)]


# ---------------------------------------------------------------------------- spec checks


def _container_checks(doc: dict, r: dict) -> dict[str, bool]:
    cs = containers(doc)
    out: dict[str, bool] = {}
    if "image" in r:
        out["image"] = any(_str_eq(c.get("image"), r["image"]) for c in cs)
    if r.get("port") and r["kind"] in ("Deployment", "StatefulSet"):
        out["port"] = any(
            _str_eq(p.get("containerPort"), r["port"])
            for c in cs
            for p in _as_list(c.get("ports"))
            if isinstance(p, dict)
        )
    if r.get("env"):

        def has_env(k, v):
            return any(
                isinstance(e, dict) and e.get("name") == k and _str_eq(e.get("value"), v)
                for c in cs
                for e in _as_list(c.get("env"))
            )

        out["env"] = all(has_env(k, v) for k, v in r["env"].items())
    if r.get("env_from_configmap"):
        cm = r["env_from_configmap"]

        def loads_all(c):
            if any(
                _str_eq(_get(e, "configMapRef", "name"), cm) for e in _as_list(c.get("envFrom"))
            ):
                return True
            # equivalent: one configMapKeyRef per key of the requested ConfigMap
            refs = [_get(e, "valueFrom", "configMapKeyRef") for e in _as_list(c.get("env"))]
            found = {_get(x, "key") for x in refs if _str_eq(_get(x, "name"), cm)}
            return bool(r.get("configmap_keys")) and set(r["configmap_keys"]) <= found

        out["env_from_configmap"] = any(loads_all(c) for c in cs)
    if r.get("resources"):
        want = r["resources"]

        def res_ok(c):
            res = c.get("resources") or {}
            return (
                qty_equal(_get(res, "requests", "cpu"), want["cpu_request"])
                and qty_equal(_get(res, "limits", "cpu"), want["cpu_limit"])
                and qty_equal(_get(res, "requests", "memory"), want["memory_request"])
                and qty_equal(_get(res, "limits", "memory"), want["memory_limit"])
            )

        out["resource_values"] = any(res_ok(c) for c in cs)
    if r.get("probes"):
        path = r["probes"]["path"]
        out["probe_path"] = any(
            _str_eq(_get(c, "livenessProbe", "httpGet", "path"), path)
            and _str_eq(_get(c, "readinessProbe", "httpGet", "path"), path)
            for c in cs
        )
    if r.get("command"):
        want_tokens = shlex.split(r["command"])

        def cmd_ok(c):
            tokens = [str(t) for t in _as_list(c.get("command")) + _as_list(c.get("args"))]
            if tokens == want_tokens:
                return True
            # also accept the whole command line wrapped in a shell: ["sh", "-c", "<command>"]
            return len(tokens) == 3 and tokens[1] == "-c" and tokens[2].strip() == r["command"]

        out["command"] = any(cmd_ok(c) for c in cs)
    if r.get("mount_path"):
        out["mount_path"] = any(
            _str_eq(m.get("mountPath"), r["mount_path"])
            for c in cs
            for m in _as_list(c.get("volumeMounts"))
            if isinstance(m, dict)
        )
    return out


def _kind_checks(doc: dict, r: dict) -> dict[str, bool]:  # noqa: C901 - one branch per kind
    k = r["kind"]
    spec = doc.get("spec") if isinstance(doc.get("spec"), dict) else {}
    out: dict[str, bool] = {}
    if k in ("Deployment", "StatefulSet"):
        out["replicas"] = _str_eq(spec.get("replicas"), r["replicas"])
    if k == "StatefulSet":
        out["service_name"] = _str_eq(spec.get("serviceName"), r["service_name"])
        vcts = [v for v in _as_list(spec.get("volumeClaimTemplates")) if isinstance(v, dict)]
        out["storage"] = any(
            qty_equal(_get(v, "spec", "resources", "requests", "storage"), r["storage"])
            for v in vcts
        )
        if r.get("storage_class"):
            out["storage_class"] = any(
                _str_eq(_get(v, "spec", "storageClassName"), r["storage_class"]) for v in vcts
            )
    elif k == "Service":
        ports = [p for p in _as_list(spec.get("ports")) if isinstance(p, dict)]
        out["type"] = _str_eq(spec.get("type", "ClusterIP"), r["type"])
        out["port"] = any(_str_eq(p.get("port"), r["port"]) for p in ports)
        out["target_port"] = any(
            _str_eq(p.get("targetPort", p.get("port")), r["target_port"]) for p in ports
        )
        out["selector"] = r["selector"] in _selector_values(spec.get("selector"))
    elif k == "ConfigMap":
        data = doc.get("data") if isinstance(doc.get("data"), dict) else {}
        out["data"] = all(_str_eq(data.get(key), v) for key, v in r["data"].items())
    elif k == "Secret":
        keys = set()
        for field in ("stringData", "data"):
            if isinstance(doc.get(field), dict):
                keys |= set(doc[field])
        out["keys"] = all(key in keys for key in r["keys"])
    elif k == "Ingress":
        rules = [x for x in _as_list(spec.get("rules")) if isinstance(x, dict)]
        paths = [
            p for x in rules for p in _as_list(_get(x, "http", "paths")) if isinstance(p, dict)
        ]
        out["host"] = any(_str_eq(x.get("host"), r["host"]) for x in rules)
        out["path"] = any(_str_eq(p.get("path"), r["path"]) for p in paths)
        out["backend_service"] = any(
            _str_eq(_get(p, "backend", "service", "name"), r["service"]) for p in paths
        )
        out["backend_port"] = any(
            _str_eq(_get(p, "backend", "service", "port", "number"), r["service_port"])
            for p in paths
        )
        annotation = _get(doc, "metadata", "annotations", "kubernetes.io/ingress.class")
        out["ingress_class"] = _str_eq(spec.get("ingressClassName"), r["ingress_class"]) or (
            _str_eq(annotation, r["ingress_class"])
        )
        if r.get("tls_secret"):
            out["tls_secret"] = any(
                isinstance(t, dict) and _str_eq(t.get("secretName"), r["tls_secret"])
                for t in _as_list(spec.get("tls"))
            )
    elif k == "HorizontalPodAutoscaler":
        out["target"] = _str_eq(_get(spec, "scaleTargetRef", "name"), r["target"])
        out["min_replicas"] = _str_eq(spec.get("minReplicas"), r["min_replicas"])
        out["max_replicas"] = _str_eq(spec.get("maxReplicas"), r["max_replicas"])
        utils = [
            _get(m, "resource", "target", "averageUtilization")
            for m in _as_list(spec.get("metrics"))
            if _get(m, "resource", "name") == "cpu"
        ] + [spec.get("targetCPUUtilizationPercentage")]
        out["cpu_percent"] = any(_str_eq(u, r["cpu_percent"]) for u in utils)
    elif k == "CronJob":
        sched = spec.get("schedule")
        out["schedule"] = isinstance(sched, str) and sched.split() == r["schedule"].split()
        if r.get("concurrency_policy"):
            out["concurrency_policy"] = _str_eq(
                spec.get("concurrencyPolicy"), r["concurrency_policy"]
            )
    elif k == "PersistentVolumeClaim":
        out["storage"] = qty_equal(_get(spec, "resources", "requests", "storage"), r["storage"])
        out["access_mode"] = r["access_mode"] in _as_list(spec.get("accessModes"))
        if r.get("storage_class"):
            out["storage_class"] = _str_eq(spec.get("storageClassName"), r["storage_class"])
    elif k == "NetworkPolicy":
        rules = [x for x in _as_list(spec.get("ingress")) if isinstance(x, dict)]
        out["pod_selector"] = r["app"] in _selector_values(spec.get("podSelector"))
        out["from_selector"] = any(
            r["from_app"] in _selector_values(f.get("podSelector"))
            for x in rules
            for f in _as_list(x.get("from"))
            if isinstance(f, dict)
        )
        out["port"] = any(
            _str_eq(p.get("port"), r["port"])
            for x in rules
            for p in _as_list(x.get("ports"))
            if isinstance(p, dict)
        )
    return out


# ---------------------------------------------------------------------- best-practice checks


def _bp_checks(doc: dict, r: dict) -> dict[str, bool]:
    cs = containers(doc)
    out: dict[str, bool] = {}
    if r.get("resources"):
        out["resources_complete"] = bool(cs) and all(
            all(
                _get(c, "resources", sec, res) is not None
                for sec in ("requests", "limits")
                for res in ("cpu", "memory")
            )
            for c in cs
        )
    if r.get("probes"):
        out["probes_complete"] = bool(cs) and all(
            isinstance(c.get("livenessProbe"), dict) and isinstance(c.get("readinessProbe"), dict)
            for c in cs
        )
    if r.get("hardened"):
        pod_sc = pod_spec(doc).get("securityContext") or {}

        def hardened(c):
            sc = c.get("securityContext")
            sc = sc if isinstance(sc, dict) else {}
            non_root = sc.get("runAsNonRoot", _get(pod_sc, "runAsNonRoot")) is True
            drop = [str(x).upper() for x in _as_list(_get(sc, "capabilities", "drop"))]
            return (
                non_root
                and sc.get("allowPrivilegeEscalation") is False
                and sc.get("readOnlyRootFilesystem") is True
                and "ALL" in drop
            )

        out["security_context"] = bool(cs) and all(hardened(c) for c in cs)
    if r.get("labels"):
        out["labels"] = all(
            _str_eq(_get(doc, "metadata", "labels", k), v) for k, v in r["labels"].items()
        )
    return out


def _perfect_doc_checks(r: dict) -> dict[str, bool]:
    from k8sllm.render import RENDERERS

    doc = RENDERERS[r["kind"]](r)
    return _checks_for(doc, r)


def _checks_for(doc: dict, r: dict) -> dict[str, tuple[str, bool]]:
    out: dict[str, tuple[str, bool]] = {
        "kind": ("spec", doc.get("kind") == r["kind"]),
        "name": ("spec", _str_eq(_get(doc, "metadata", "name"), r["name"])),
    }
    if r.get("namespace"):
        out["namespace"] = ("spec", _str_eq(_get(doc, "metadata", "namespace"), r["namespace"]))
    for k, v in {**_container_checks(doc, r), **_kind_checks(doc, r)}.items():
        out[k] = ("spec", v)
    for k, v in _bp_checks(doc, r).items():
        out[k] = ("bp", v)
    return out


def _find_doc(docs: list[dict], r: dict) -> dict | None:
    same_kind = [d for d in docs if d.get("kind") == r["kind"]]
    for d in same_kind:
        if _get(d, "metadata", "name") == r["name"]:
            return d
    return same_kind[0] if same_kind else None


def match(docs: list[Any], resources: list[dict]) -> list[dict]:
    """Return one record per (resource, check): {resource, kind, check, category, ok}."""
    docs = [d for d in docs if isinstance(d, dict)]
    results = []
    configmaps = {r["name"]: list(r["data"]) for r in resources if r["kind"] == "ConfigMap"}
    for i, r in enumerate(resources):
        if r.get("env_from_configmap"):
            r = {**r, "configmap_keys": configmaps.get(r["env_from_configmap"], [])}
        doc = _find_doc(docs, r)
        expected = _perfect_doc_checks(r)
        actual = _checks_for(doc, r) if doc is not None else {}
        for check, (category, _) in expected.items():
            ok = actual.get(check, (category, False))[1]
            results.append(
                {
                    "resource": i,
                    "kind": r["kind"],
                    "check": check,
                    "category": category,
                    "ok": bool(ok),
                }
            )
    return results
