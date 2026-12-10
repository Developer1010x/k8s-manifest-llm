"""Render a resource *spec* (what the user asked for) into the reference Kubernetes manifest.

A spec is a plain, JSON-serialisable dict such as::

    {"kind": "Deployment", "name": "web", "image": "nginx:1.27", "replicas": 3, "port": 8080}

The renderer is the single source of ground truth for the training targets. The evaluator never
compares model output with this text; it checks the *spec* against the parsed model output (see
``spec_match.py``), so any manifest that satisfies the request scores, not only this exact one.
"""

from __future__ import annotations

import shlex
from typing import Any

import yaml

APP_LABEL = "app.kubernetes.io/name"
PLACEHOLDER = "REPLACE_ME"

# Pod/container hardening rendered when the request asks for a hardened workload.
POD_SECURITY = {"runAsNonRoot": True, "seccompProfile": {"type": "RuntimeDefault"}}
CONTAINER_SECURITY = {
    "allowPrivilegeEscalation": False,
    "readOnlyRootFilesystem": True,
    "capabilities": {"drop": ["ALL"]},
}


def _metadata(spec: dict) -> dict:
    meta: dict[str, Any] = {"name": spec["name"]}
    if spec.get("namespace"):
        meta["namespace"] = spec["namespace"]
    labels = {APP_LABEL: spec.get("app", spec["name"])}
    labels.update(spec.get("labels") or {})
    meta["labels"] = labels
    return meta


def _container(spec: dict) -> dict:
    c: dict[str, Any] = {"name": spec["name"], "image": spec["image"]}
    if spec.get("command"):
        c["command"] = shlex.split(spec["command"])
    if spec.get("port"):
        c["ports"] = [{"containerPort": spec["port"]}]
    if spec.get("env"):
        c["env"] = [{"name": k, "value": v} for k, v in spec["env"].items()]
    if spec.get("env_from_configmap"):
        c["envFrom"] = [{"configMapRef": {"name": spec["env_from_configmap"]}}]
    if spec.get("resources"):
        r = spec["resources"]
        c["resources"] = {
            "requests": {"cpu": r["cpu_request"], "memory": r["memory_request"]},
            "limits": {"cpu": r["cpu_limit"], "memory": r["memory_limit"]},
        }
    if spec.get("probes"):
        p = spec["probes"]
        probe = {"httpGet": {"path": p["path"], "port": spec["port"]}}
        c["livenessProbe"] = probe
        c["readinessProbe"] = {"httpGet": dict(probe["httpGet"])}
    if spec.get("mount_path"):
        c["volumeMounts"] = [{"name": "data", "mountPath": spec["mount_path"]}]
    if spec.get("hardened"):
        c["securityContext"] = {
            "allowPrivilegeEscalation": False,
            "readOnlyRootFilesystem": True,
            "capabilities": {"drop": ["ALL"]},
        }
    return c


def _pod_spec(spec: dict, restart_policy: str | None = None) -> dict:
    pod: dict[str, Any] = {}
    if restart_policy:
        pod["restartPolicy"] = restart_policy
    if spec.get("hardened"):
        pod["securityContext"] = {
            "runAsNonRoot": POD_SECURITY["runAsNonRoot"],
            "seccompProfile": dict(POD_SECURITY["seccompProfile"]),
        }
    pod["containers"] = [_container(spec)]
    return pod


def _pod_template(spec: dict, restart_policy: str | None = None) -> dict:
    labels = {APP_LABEL: spec["name"]}
    labels.update(spec.get("labels") or {})
    return {"metadata": {"labels": labels}, "spec": _pod_spec(spec, restart_policy)}


def render_deployment(s: dict) -> dict:
    return {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": _metadata(s),
        "spec": {
            "replicas": s["replicas"],
            "selector": {"matchLabels": {APP_LABEL: s["name"]}},
            "template": _pod_template(s),
        },
    }


def render_statefulset(s: dict) -> dict:
    pvc_spec: dict[str, Any] = {"accessModes": ["ReadWriteOnce"]}
    if s.get("storage_class"):
        pvc_spec["storageClassName"] = s["storage_class"]
    pvc_spec["resources"] = {"requests": {"storage": s["storage"]}}
    return {
        "apiVersion": "apps/v1",
        "kind": "StatefulSet",
        "metadata": _metadata(s),
        "spec": {
            "serviceName": s["service_name"],
            "replicas": s["replicas"],
            "selector": {"matchLabels": {APP_LABEL: s["name"]}},
            "template": _pod_template(s),
            "volumeClaimTemplates": [{"metadata": {"name": "data"}, "spec": pvc_spec}],
        },
    }


def render_service(s: dict) -> dict:
    spec: dict[str, Any] = {"type": s["type"], "selector": {APP_LABEL: s["selector"]}}
    spec["ports"] = [
        {"name": "http", "port": s["port"], "targetPort": s["target_port"], "protocol": "TCP"}
    ]
    return {"apiVersion": "v1", "kind": "Service", "metadata": _metadata(s), "spec": spec}


def render_configmap(s: dict) -> dict:
    return {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": _metadata(s),
        "data": dict(s["data"]),
    }


def render_secret(s: dict) -> dict:
    return {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": _metadata(s),
        "type": "Opaque",
        "stringData": {k: PLACEHOLDER for k in s["keys"]},
    }


def render_ingress(s: dict) -> dict:
    spec: dict[str, Any] = {"ingressClassName": s["ingress_class"]}
    if s.get("tls_secret"):
        spec["tls"] = [{"hosts": [s["host"]], "secretName": s["tls_secret"]}]
    spec["rules"] = [
        {
            "host": s["host"],
            "http": {
                "paths": [
                    {
                        "path": s["path"],
                        "pathType": "Prefix",
                        "backend": {
                            "service": {
                                "name": s["service"],
                                "port": {"number": s["service_port"]},
                            }
                        },
                    }
                ]
            },
        }
    ]
    return {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "Ingress",
        "metadata": _metadata(s),
        "spec": spec,
    }


def render_hpa(s: dict) -> dict:
    return {
        "apiVersion": "autoscaling/v2",
        "kind": "HorizontalPodAutoscaler",
        "metadata": _metadata(s),
        "spec": {
            "scaleTargetRef": {"apiVersion": "apps/v1", "kind": "Deployment", "name": s["target"]},
            "minReplicas": s["min_replicas"],
            "maxReplicas": s["max_replicas"],
            "metrics": [
                {
                    "type": "Resource",
                    "resource": {
                        "name": "cpu",
                        "target": {"type": "Utilization", "averageUtilization": s["cpu_percent"]},
                    },
                }
            ],
        },
    }


def render_cronjob(s: dict) -> dict:
    spec: dict[str, Any] = {"schedule": s["schedule"]}
    if s.get("concurrency_policy"):
        spec["concurrencyPolicy"] = s["concurrency_policy"]
    spec["jobTemplate"] = {"spec": {"template": {"spec": _pod_spec(s, "OnFailure")}}}
    return {"apiVersion": "batch/v1", "kind": "CronJob", "metadata": _metadata(s), "spec": spec}


def render_pvc(s: dict) -> dict:
    spec: dict[str, Any] = {"accessModes": [s["access_mode"]]}
    if s.get("storage_class"):
        spec["storageClassName"] = s["storage_class"]
    spec["resources"] = {"requests": {"storage": s["storage"]}}
    return {
        "apiVersion": "v1",
        "kind": "PersistentVolumeClaim",
        "metadata": _metadata(s),
        "spec": spec,
    }


def render_networkpolicy(s: dict) -> dict:
    return {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "NetworkPolicy",
        "metadata": _metadata(s),
        "spec": {
            "podSelector": {"matchLabels": {APP_LABEL: s["app"]}},
            "policyTypes": ["Ingress"],
            "ingress": [
                {
                    "from": [{"podSelector": {"matchLabels": {APP_LABEL: s["from_app"]}}}],
                    "ports": [{"protocol": "TCP", "port": s["port"]}],
                }
            ],
        },
    }


RENDERERS = {
    "Deployment": render_deployment,
    "StatefulSet": render_statefulset,
    "Service": render_service,
    "ConfigMap": render_configmap,
    "Secret": render_secret,
    "Ingress": render_ingress,
    "HorizontalPodAutoscaler": render_hpa,
    "CronJob": render_cronjob,
    "PersistentVolumeClaim": render_pvc,
    "NetworkPolicy": render_networkpolicy,
}


def render(resources: list[dict]) -> str:
    """Render a list of resource specs as one multi-document YAML string."""
    docs = [RENDERERS[r["kind"]](r) for r in resources]
    return "---\n".join(
        yaml.safe_dump(d, sort_keys=False, default_flow_style=False, width=1000) for d in docs
    )
