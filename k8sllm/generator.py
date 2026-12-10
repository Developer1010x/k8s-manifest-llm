"""Programmatic generator of (natural-language request, Kubernetes manifest) pairs.

Every example is built from a *spec* (the requested properties) so its ground truth is known
exactly. Two disjoint "worlds" exist:

* ``train`` (also used for ``valid``): one pool of names/images/namespaces/ports/... and one set
  of phrasing templates;
* ``test``: a different pool of parameter values and a different set of phrasing templates,
  assembled with a different sentence structure.

So a test prompt can only be solved by understanding the request, not by recalling a training
string. ``tests/test_leakage.py`` enforces the disjointness.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from k8sllm.render import render

KINDS = [
    "Deployment",
    "Service",
    "ConfigMap",
    "Secret",
    "Ingress",
    "HorizontalPodAutoscaler",
    "CronJob",
    "StatefulSet",
    "PersistentVolumeClaim",
    "NetworkPolicy",
]
COMBOS = [
    "Deployment+Service",
    "Deployment+Service+Ingress",
    "Deployment+HPA",
    "ConfigMap+Deployment",
]
TASKS = KINDS + COMBOS

# --------------------------------------------------------------------------------------------
# Parameter pools: train and test values are disjoint wherever the value is free text.
# --------------------------------------------------------------------------------------------
POOLS: dict[str, dict[str, list]] = {
    "train": {
        "name_stem": [
            "api",
            "web",
            "auth",
            "billing",
            "search",
            "orders",
            "cart",
            "catalog",
            "checkout",
            "inventory",
            "users",
            "profile",
            "notify",
            "report",
            "gateway",
            "media",
            "payments",
            "ledger",
            "metrics",
            "shipping",
        ],
        "name_suffix": ["", "-svc", "-server", "-worker", "-v2", "-backend", "-frontend", "-core"],
        "image": [
            "nginx:1.27",
            "redis:7.2",
            "postgres:16",
            "python:3.12-slim",
            "node:20-alpine",
            "golang:1.22",
            "busybox:1.36",
            "alpine:3.20",
            "mysql:8.0",
            "rabbitmq:3.13",
        ],
        "registry": ["ghcr.io/acme", "registry.example.com/team"],
        "namespace": [
            "prod",
            "staging",
            "dev",
            "platform",
            "payments",
            "data",
            "team-a",
            "backend",
        ],
        "port": [80, 8080, 3000, 5000, 8000, 9090, 6379, 5432],
        "env_key": [
            "LOG_LEVEL",
            "APP_ENV",
            "CACHE_TTL",
            "FEATURE_FLAGS",
            "DB_HOST",
            "REGION",
            "WORKERS",
            "TIMEOUT_SECONDS",
        ],
        "env_value": [
            "debug",
            "info",
            "production",
            "300",
            "eu-west-2",
            "4",
            "db.internal",
            "enabled",
        ],
        "cpu": [("100m", "500m"), ("250m", "1"), ("500m", "2"), ("200m", "800m")],
        "memory": [("128Mi", "256Mi"), ("256Mi", "512Mi"), ("512Mi", "1Gi")],
        "probe_path": ["/healthz", "/health", "/ready", "/livez"],
        "label_key": ["team", "tier", "env"],
        "label_value": ["platform", "frontend", "backend", "data", "core"],
        "domain": ["example.com", "internal.acme.io"],
        "ingress_path": ["/", "/api", "/v1"],
        "ingress_class": ["nginx", "traefik"],
        "hpa_min": [1, 2, 3],
        "hpa_max": [5, 6, 8, 10],
        "cpu_percent": [50, 60, 70, 80],
        "every_minutes": [5, 15, 30],
        "daily_hour": [0, 1, 2, 3, 6],
        "weekday": [("Sunday", 0), ("Wednesday", 3), ("Friday", 5)],
        "command": [
            "python manage.py clearsessions",
            "sh -c 'echo backup started'",
            "/app/cleanup --older-than 7d",
            "node scripts/sync.js",
        ],
        "concurrency": ["Forbid", "Replace"],
        "storage": ["1Gi", "5Gi", "10Gi", "20Gi"],
        "storage_class": ["standard", "gp3", "fast-ssd"],
        "mount_path": ["/data", "/var/lib/data"],
        "access_mode": ["ReadWriteOnce", "ReadWriteMany"],
        "svc_type": ["ClusterIP", "NodePort", "LoadBalancer"],
        "cm_key": ["APP_MODE", "LOG_FORMAT", "MAX_UPLOAD_MB", "THEME", "LOCALE"],
        "cm_value": ["standalone", "json", "25", "dark", "en-GB"],
        "secret_key": ["DB_PASSWORD", "API_KEY", "JWT_SECRET", "REDIS_PASSWORD"],
    },
    "test": {
        "name_stem": [
            "pricing",
            "quotes",
            "booking",
            "invoice",
            "tracker",
            "feed",
            "chat",
            "upload",
            "review",
            "loyalty",
            "fraud",
            "geo",
        ],
        "name_suffix": ["", "-app", "-engine", "-node", "-v3", "-edge"],
        "image": [
            "caddy:2.8",
            "memcached:1.6",
            "mariadb:11.4",
            "ruby:3.3-slim",
            "eclipse-temurin:21-jre",
            "mongo:7.0",
            "traefik/whoami:v1.10",
        ],
        "registry": ["quay.io/example", "docker.io/contoso"],
        "namespace": ["qa", "edge", "analytics", "sandbox", "ops-tools"],
        "port": [8081, 8443, 4000, 7000, 9000, 8888],
        "env_key": ["MAX_CONNECTIONS", "TZ", "QUEUE_NAME", "RETRY_LIMIT", "METRICS_ENABLED"],
        "env_value": ["200", "Europe/London", "jobs-high", "5", "true-ish", "verbose"],
        "cpu": [("150m", "600m"), ("300m", "1200m"), ("750m", "1500m")],
        "memory": [("192Mi", "384Mi"), ("384Mi", "768Mi"), ("768Mi", "2Gi")],
        "probe_path": ["/status", "/ping", "/_health"],
        "label_key": ["owner", "component"],
        "label_value": ["sre", "storefront", "ml", "edge-team"],
        "domain": ["test.example.org", "apps.contoso.net"],
        "ingress_path": ["/app", "/console"],
        "ingress_class": ["haproxy", "contour"],
        "hpa_min": [4, 5],
        "hpa_max": [12, 15, 20],
        "cpu_percent": [65, 75, 85],
        "every_minutes": [10, 20],
        "daily_hour": [4, 5, 23],
        "weekday": [("Monday", 1), ("Saturday", 6)],
        "command": [
            "bundle exec rake reports:nightly",
            "java -jar /opt/export.jar --full",
            "/bin/rotate-logs --keep 14",
        ],
        "concurrency": ["Forbid", "Replace"],
        "storage": ["2Gi", "8Gi", "50Gi"],
        "storage_class": ["premium-rwo", "local-path"],
        "mount_path": ["/srv/store", "/var/lib/db"],
        "access_mode": ["ReadWriteOnce", "ReadOnlyMany"],
        "svc_type": ["ClusterIP", "NodePort", "LoadBalancer"],
        "cm_key": ["CACHE_DIR", "BATCH_SIZE", "FEATURE_X", "CURRENCY"],
        "cm_value": ["/tmp/cache", "64", "on", "GBP"],
        "secret_key": ["SMTP_PASSWORD", "OAUTH_CLIENT_SECRET", "WEBHOOK_TOKEN"],
    },
}

# --------------------------------------------------------------------------------------------
# Phrasing templates. Train and test use disjoint template sets *and* different assembly.
# --------------------------------------------------------------------------------------------
KIND_WORDS = {
    "Deployment": ["Deployment", "deployment"],
    "Service": ["Service", "service"],
    "ConfigMap": ["ConfigMap", "config map"],
    "Secret": ["Secret", "secret"],
    "Ingress": ["Ingress", "ingress"],
    "HorizontalPodAutoscaler": ["HorizontalPodAutoscaler", "HPA", "horizontal pod autoscaler"],
    "CronJob": ["CronJob", "cron job"],
    "StatefulSet": ["StatefulSet", "stateful set"],
    "PersistentVolumeClaim": ["PersistentVolumeClaim", "PVC", "persistent volume claim"],
    "NetworkPolicy": ["NetworkPolicy", "network policy"],
}

PHRASES: dict[str, dict[str, list[str]]] = {
    "opener": {
        "train": [
            "Create {a_kind} named {name}",
            "Write a Kubernetes {kind} called {name}",
            "I need {a_kind} {name}",
            "Give me YAML for {a_kind} named {name}",
            "Define {a_kind} {name}",
        ],
        "test": [
            "Generate the manifest for {a_kind} with the name {name}",
            "Could you produce {a_kind} resource, name it {name}",
        ],
    },
    "namespace": {
        "train": ["in the {namespace} namespace", "in namespace {namespace}"],
        "test": ["it should live in {namespace}", "put it under the {namespace} ns"],
    },
    "image": {
        "train": ["using the image {image}", "image {image}", "based on {image}"],
        "test": ["the container image is {image}", "it is built from {image}"],
    },
    "replicas": {
        "train": [
            "with {replicas} replicas",
            "running {replicas} pods",
            "scaled to {replicas} replicas",
        ],
        "test": ["keep {replicas} instances up", "I want {replicas} copies running"],
    },
    "port": {
        "train": [
            "listening on port {port}",
            "exposing container port {port}",
            "serving on {port}",
        ],
        "test": ["the app binds to {port}", "open port {port} in the container"],
    },
    "env": {
        "train": ["with environment variables {env}", "set env {env}"],
        "test": ["its env vars are {env}", "configure {env} in the environment"],
    },
    "resources": {
        "train": [
            "requesting {cpu_request} CPU and {memory_request} memory with limits of "
            "{cpu_limit} CPU and {memory_limit} memory",
            "resource requests cpu={cpu_request} memory={memory_request}, limits "
            "cpu={cpu_limit} memory={memory_limit}",
        ],
        "test": [
            "reserve {cpu_request} of CPU and {memory_request} of memory but never let it "
            "exceed {cpu_limit} CPU / {memory_limit} memory"
        ],
    },
    "probes": {
        "train": [
            "with liveness and readiness probes on {path}",
            "health-checked via HTTP GET {path} for both liveness and readiness",
        ],
        "test": ["the kubelet should check {path} to decide liveness and readiness"],
    },
    "hardened": {
        "train": [
            "hardened: run as non-root, no privilege escalation, read-only root "
            "filesystem, drop all capabilities",
            "following security best practices (non-root, read-only root FS, no "
            "privilege escalation, all capabilities dropped)",
        ],
        "test": [
            "lock it down to the restricted Pod Security Standard (non-root, read-only "
            "rootfs, drop ALL caps, no privilege escalation)"
        ],
    },
    "labels": {
        "train": ["labelled {labels}", "with labels {labels}"],
        "test": ["tag it with {labels}"],
    },
    "svc_type": {
        "train": ["of type {type}", "with type {type}"],
        "test": ["make it a {type} service"],
    },
    "svc_ports": {
        "train": [
            "exposing port {port} and forwarding to target port {target_port}",
            "mapping port {port} to container port {target_port}",
        ],
        "test": ["it listens on {port} and sends traffic to pod port {target_port}"],
    },
    "svc_selector": {
        "train": ["selecting pods labelled app {selector}", "routing to the {selector} pods"],
        "test": ["it sits in front of the {selector} workload"],
    },
    "cm_data": {
        "train": ["containing {data}", "with the keys {data}"],
        "test": ["it holds the settings {data}"],
    },
    "secret_keys": {
        "train": [
            "with keys {keys} (placeholder values)",
            "holding {keys}, using placeholder values only",
        ],
        "test": ["it stores the credentials {keys}; leave dummy values in place of the real ones"],
    },
    "ing_rule": {
        "train": [
            "routing {host}{path} to service {service} on port {service_port}",
            "for host {host}, path {path} -> {service}:{service_port}",
        ],
        "test": ["send http://{host}{path} to the {service} service (port {service_port})"],
    },
    "ing_class": {
        "train": ["using ingress class {ingress_class}", "with ingressClassName {ingress_class}"],
        "test": ["it is handled by the {ingress_class} controller"],
    },
    "ing_tls": {
        "train": ["terminating TLS with secret {tls_secret}", "with TLS from secret {tls_secret}"],
        "test": ["the certificate lives in the {tls_secret} secret"],
    },
    "hpa_target": {
        "train": ["scaling the deployment {target}", "for deployment {target}"],
        "test": ["it autoscales the {target} deployment"],
    },
    "hpa_range": {
        "train": [
            "between {min_replicas} and {max_replicas} replicas",
            "min {min_replicas} max {max_replicas}",
        ],
        "test": ["anywhere from {min_replicas} up to {max_replicas} pods"],
    },
    "hpa_cpu": {
        "train": ["targeting {cpu_percent}% CPU utilisation", "at {cpu_percent}% average CPU"],
        "test": ["keep CPU around {cpu_percent} percent"],
    },
    "schedule": {
        "train": ["running {schedule_text}", "scheduled {schedule_text}"],
        "test": ["it has to fire {schedule_text}"],
    },
    "command": {
        "train": ['that runs "{command}"', "executing `{command}`"],
        "test": ["its command line is '{command}'"],
    },
    "concurrency": {
        "train": [
            "with concurrencyPolicy {concurrency_policy}",
            "concurrency policy {concurrency_policy}",
        ],
        "test": ["set the concurrency policy to {concurrency_policy}"],
    },
    "sts_service": {
        "train": ["with headless service {service_name}", "governed by service {service_name}"],
        "test": ["its serviceName is {service_name}"],
    },
    "sts_storage": {
        "train": [
            "with a {storage} volume per replica mounted at {mount_path}",
            "each pod getting {storage} of storage at {mount_path}",
        ],
        "test": ["persist {storage} per pod under {mount_path}"],
    },
    "storage_class": {
        "train": ["on storage class {storage_class}", "using the {storage_class} storage class"],
        "test": ["provision it from {storage_class}"],
    },
    "pvc_size": {
        "train": ["requesting {storage}", "of size {storage}"],
        "test": ["it must hold {storage}"],
    },
    "pvc_mode": {
        "train": ["with access mode {access_mode}", "access mode {access_mode}"],
        "test": ["mountable as {access_mode}"],
    },
    "netpol": {
        "train": [
            "that only allows ingress to {app} pods from {from_app} pods on TCP port {port}",
            "allowing traffic from {from_app} to {app} on port {port}",
        ],
        "test": ["only {from_app} may open connections to {app}, on port {port}"],
    },
    "combo_svc": {
        "train": [
            "Expose it with a {type} Service on port {svc_port}",
            "Also add a {type} Service named {name} on port {svc_port}",
        ],
        "test": ["Put a {type} Service in front of it on port {svc_port}"],
    },
    "combo_ing": {
        "train": [
            "and an Ingress for host {host} (path /) using class {ingress_class}",
            "plus an Ingress on {host} path / with ingress class {ingress_class}",
        ],
        "test": ["then publish it at http://{host}/ through an Ingress ({ingress_class} class)"],
    },
    "combo_hpa": {
        "train": [
            "Add an HPA scaling it between {min_replicas} and {max_replicas} replicas at "
            "{cpu_percent}% CPU",
            "Autoscale it with a HorizontalPodAutoscaler (min {min_replicas}, max "
            "{max_replicas}, {cpu_percent}% CPU)",
        ],
        "test": [
            "Let an autoscaler move it from {min_replicas} to {max_replicas} pods, aiming "
            "for {cpu_percent} percent CPU"
        ],
    },
    "combo_cm": {
        "train": [
            "Create a ConfigMap {cm_name} with {data} and a Deployment {name}",
            "I need a ConfigMap called {cm_name} containing {data}, plus a Deployment named {name}",
        ],
        "test": [
            "Two resources please: a ConfigMap {cm_name} holding {data}, and a Deployment {name}"
        ],
    },
    "combo_cm_envfrom": {
        "train": [
            "that loads every key of {cm_name} as environment variables",
            "with envFrom pointing at {cm_name}",
        ],
        "test": ["all of {cm_name} should end up in its environment"],
    },
    "combo_same": {
        "train": ["Use the name {name} for every resource"],
        "test": ["Everything shares the name {name}"],
    },
    "combo_ns": {
        "train": ["Put all resources in namespace {namespace}"],
        "test": ["The whole lot belongs in {namespace}"],
    },
    "combo_opener": {
        "train": ["Create a Deployment named {name}", "Write a Deployment called {name}"],
        "test": ["Generate a Deployment with the name {name}"],
    },
}


# --------------------------------------------------------------------------------------------


@dataclass
class _Builder:
    """Collects clauses + spec for one example, recording which templates were used."""

    rng: random.Random
    world: str  # "train" or "test"
    clauses: list[str] = field(default_factory=list)
    templates: list[str] = field(default_factory=list)

    def pool(self, key: str):
        return self.rng.choice(POOLS[self.world][key])

    def phrase(self, key: str, **values) -> str:
        options = PHRASES[key][self.world]
        i = self.rng.randrange(len(options))
        self.templates.append(f"{key}.{self.world}.{i}")
        return options[i].format(**values)

    def add(self, key: str, **values) -> None:
        self.clauses.append(self.phrase(key, **values))


def _name(b: _Builder) -> str:
    return b.pool("name_stem") + b.pool("name_suffix")


def _image(b: _Builder, name: str) -> str:
    if b.rng.random() < 0.3:
        tag = f"{b.rng.randint(1, 3)}.{b.rng.randint(0, 9)}.{b.rng.randint(0, 9)}"
        return f"{b.pool('registry')}/{name}:{tag}"
    return b.pool("image")


def _kv_text(b: _Builder, pairs: dict) -> str:
    if b.world == "train":
        return ", ".join(f"{k}={v}" for k, v in pairs.items())
    return " and ".join(f"{k} set to {v}" for k, v in pairs.items())


def _list_text(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _schedule(b: _Builder) -> tuple[str, str]:
    """Return (natural-language text, cron expression)."""
    choice = b.rng.randrange(4)
    if choice == 0:
        n = b.pool("every_minutes")
        return f"every {n} minutes", f"*/{n} * * * *"
    if choice == 1:
        h = b.pool("daily_hour")
        m = b.rng.choice([0, 15, 30, 45])
        return f"every day at {h:02d}:{m:02d}", f"{m} {h} * * *"
    if choice == 2:
        (day, dow), h = b.pool("weekday"), b.pool("daily_hour")
        return f"every {day} at {h:02d}:00", f"0 {h} * * {dow}"
    # literal cron expression
    n, h = b.pool("every_minutes"), b.pool("daily_hour")
    cron = b.rng.choice([f"*/{n} * * * *", f"0 {h} * * *", f"30 {h} * * 1-5"])
    return f'on the cron schedule "{cron}"', cron


def _workload_options(b: _Builder, spec: dict, allow_port: bool = True) -> None:
    """Optional best-practice / config fields shared by Deployment, StatefulSet and CronJob."""
    if b.rng.random() < 0.35:
        keys = b.rng.sample(POOLS[b.world]["env_key"], b.rng.randint(1, 2))
        spec["env"] = {k: b.pool("env_value") for k in keys}
        b.add("env", env=_kv_text(b, spec["env"]))
    if b.rng.random() < 0.4:
        (cr, cl), (mr, ml) = b.pool("cpu"), b.pool("memory")
        spec["resources"] = {
            "cpu_request": cr,
            "cpu_limit": cl,
            "memory_request": mr,
            "memory_limit": ml,
        }
        b.add("resources", **spec["resources"])
    if allow_port and spec.get("port") and b.rng.random() < 0.35:
        spec["probes"] = {"path": b.pool("probe_path")}
        b.add("probes", path=spec["probes"]["path"])
    if b.rng.random() < 0.3:
        spec["hardened"] = True
        b.add("hardened")
    if b.rng.random() < 0.25:
        spec["labels"] = {b.pool("label_key"): b.pool("label_value")}
        b.add("labels", labels=_kv_text(b, spec["labels"]))


def _maybe_namespace(b: _Builder, spec: dict, p: float = 0.4) -> None:
    if b.rng.random() < p:
        spec["namespace"] = b.pool("namespace")
        b.add("namespace", namespace=spec["namespace"])


def _deployment(b: _Builder, name: str, with_options: bool = True) -> dict:
    s = {
        "kind": "Deployment",
        "name": name,
        "image": _image(b, name),
        "replicas": b.rng.randint(1, 6),
        "port": b.pool("port"),
    }
    b.add("image", image=s["image"])
    b.add("replicas", replicas=s["replicas"])
    b.add("port", port=s["port"])
    if with_options:
        _workload_options(b, s)
    return s


def _single(b: _Builder, kind: str) -> tuple[str, list[dict]]:
    name = _name(b)
    kind_word = b.rng.choice(KIND_WORDS[kind])
    article = "an" if kind_word[0] in "AEIOUaeiou" or kind_word == "HPA" else "a"
    opener = b.phrase("opener", kind=kind_word, a_kind=f"{article} {kind_word}", name=name)
    s: dict = {"kind": kind, "name": name}
    if kind == "Deployment":
        s = _deployment(b, name)
    elif kind == "StatefulSet":
        s.update(
            image=_image(b, name),
            replicas=b.rng.randint(1, 5),
            port=b.pool("port"),
            service_name=name + "-headless",
            storage=b.pool("storage"),
            mount_path=b.pool("mount_path"),
        )
        b.add("image", image=s["image"])
        b.add("replicas", replicas=s["replicas"])
        b.add("port", port=s["port"])
        b.add("sts_service", service_name=s["service_name"])
        b.add("sts_storage", storage=s["storage"], mount_path=s["mount_path"])
        if b.rng.random() < 0.5:
            s["storage_class"] = b.pool("storage_class")
            b.add("storage_class", storage_class=s["storage_class"])
        _workload_options(b, s)
    elif kind == "Service":
        s.update(
            type=b.pool("svc_type"),
            port=b.pool("port"),
            target_port=b.pool("port"),
            selector=_name(b),
        )
        b.add("svc_type", type=s["type"])
        b.add("svc_ports", port=s["port"], target_port=s["target_port"])
        b.add("svc_selector", selector=s["selector"])
    elif kind == "ConfigMap":
        keys = b.rng.sample(POOLS[b.world]["cm_key"], b.rng.randint(1, 3))
        s["data"] = {k: b.pool("cm_value") for k in keys}
        b.add("cm_data", data=_kv_text(b, s["data"]))
    elif kind == "Secret":
        s["keys"] = b.rng.sample(POOLS[b.world]["secret_key"], b.rng.randint(1, 3))
        b.add("secret_keys", keys=_list_text(s["keys"]))
    elif kind == "Ingress":
        s.update(
            host=f"{name}.{b.pool('domain')}",
            path=b.pool("ingress_path"),
            service=_name(b),
            service_port=b.pool("port"),
            ingress_class=b.pool("ingress_class"),
        )
        b.add(
            "ing_rule",
            host=s["host"],
            path=s["path"],
            service=s["service"],
            service_port=s["service_port"],
        )
        b.add("ing_class", ingress_class=s["ingress_class"])
        if b.rng.random() < 0.5:
            s["tls_secret"] = f"{name}-tls"
            b.add("ing_tls", tls_secret=s["tls_secret"])
    elif kind == "HorizontalPodAutoscaler":
        s.update(
            target=_name(b),
            min_replicas=b.pool("hpa_min"),
            max_replicas=b.pool("hpa_max"),
            cpu_percent=b.pool("cpu_percent"),
        )
        b.add("hpa_target", target=s["target"])
        b.add("hpa_range", min_replicas=s["min_replicas"], max_replicas=s["max_replicas"])
        b.add("hpa_cpu", cpu_percent=s["cpu_percent"])
    elif kind == "CronJob":
        text, cron = _schedule(b)
        s.update(schedule=cron, image=_image(b, name), command=b.pool("command"))
        b.add("schedule", schedule_text=text)
        b.add("image", image=s["image"])
        b.add("command", command=s["command"])
        if b.rng.random() < 0.4:
            s["concurrency_policy"] = b.pool("concurrency")
            b.add("concurrency", concurrency_policy=s["concurrency_policy"])
        _workload_options(b, s, allow_port=False)
    elif kind == "PersistentVolumeClaim":
        s.update(storage=b.pool("storage"), access_mode=b.pool("access_mode"))
        b.add("pvc_size", storage=s["storage"])
        b.add("pvc_mode", access_mode=s["access_mode"])
        if b.rng.random() < 0.5:
            s["storage_class"] = b.pool("storage_class")
            b.add("storage_class", storage_class=s["storage_class"])
    elif kind == "NetworkPolicy":
        s.update(app=_name(b), from_app=_name(b), port=b.pool("port"))
        while s["from_app"] == s["app"]:
            s["from_app"] = _name(b)
        b.add("netpol", app=s["app"], from_app=s["from_app"], port=s["port"])
    else:  # pragma: no cover - guarded by TASKS
        raise ValueError(kind)
    _maybe_namespace(b, s)
    return _assemble(b, opener, b.clauses), [s]


def _combo(b: _Builder, task: str) -> tuple[str, list[dict]]:
    name = _name(b)
    if task == "ConfigMap+Deployment":
        cm_name = f"{name}-config"
        keys = b.rng.sample(POOLS[b.world]["cm_key"], b.rng.randint(1, 3))
        cm = {"kind": "ConfigMap", "name": cm_name, "data": {k: b.pool("cm_value") for k in keys}}
        opener = b.phrase("combo_cm", cm_name=cm_name, name=name, data=_kv_text(b, cm["data"]))
        dep = _deployment(b, name, with_options=False)
        dep["env_from_configmap"] = cm_name
        b.add("combo_cm_envfrom", cm_name=cm_name)
        if b.rng.random() < 0.4:
            dep["namespace"] = cm["namespace"] = b.pool("namespace")
            tail = " " + b.phrase("combo_ns", namespace=dep["namespace"]) + "."
        else:
            tail = ""
        return _assemble(b, opener, b.clauses) + tail, [cm, dep]

    opener = b.phrase("combo_opener", name=name)
    dep = _deployment(b, name)
    first = _assemble(b, opener, b.clauses)
    resources = [dep]
    tail: list[str] = []
    if task in ("Deployment+Service", "Deployment+Service+Ingress"):
        svc = {
            "kind": "Service",
            "name": name,
            "type": b.pool("svc_type"),
            "port": b.pool("port"),
            "target_port": dep["port"],
            "selector": name,
        }
        tail.append(b.phrase("combo_svc", type=svc["type"], svc_port=svc["port"], name=name))
        resources.append(svc)
        if task == "Deployment+Service+Ingress":
            ing = {
                "kind": "Ingress",
                "name": name,
                "host": f"{name}.{b.pool('domain')}",
                "path": "/",
                "service": name,
                "service_port": svc["port"],
                "ingress_class": b.pool("ingress_class"),
            }
            tail.append(b.phrase("combo_ing", host=ing["host"], ingress_class=ing["ingress_class"]))
            resources.append(ing)
    elif task == "Deployment+HPA":
        hpa = {
            "kind": "HorizontalPodAutoscaler",
            "name": name,
            "target": name,
            "min_replicas": b.pool("hpa_min"),
            "max_replicas": b.pool("hpa_max"),
            "cpu_percent": b.pool("cpu_percent"),
        }
        tail.append(
            b.phrase(
                "combo_hpa",
                min_replicas=hpa["min_replicas"],
                max_replicas=hpa["max_replicas"],
                cpu_percent=hpa["cpu_percent"],
            )
        )
        resources.append(hpa)
    # State the shared name (and namespace) explicitly: the evaluator checks them on every resource,
    # so a prompt that left them implicit would fail models for something they were never told.
    sentences = [" ".join(tail), b.phrase("combo_same", name=name)]
    if b.rng.random() < 0.4:
        namespace = b.pool("namespace")
        sentences.append(b.phrase("combo_ns", namespace=namespace))
        for r in resources:
            r["namespace"] = namespace
    return first + " " + " ".join(s + "." for s in sentences), resources


def _assemble(b: _Builder, opener: str, clauses: list[str]) -> str:
    clauses = list(clauses)
    b.rng.shuffle(clauses)
    if not clauses:
        return opener + "."
    if b.world == "train":
        body = clauses[0] if len(clauses) == 1 else ", ".join(clauses[:-1]) + " and " + clauses[-1]
        return f"{opener} {body}."
    # test world: one short sentence per requirement
    return opener + ". " + " ".join(c[0].upper() + c[1:] + "." for c in clauses)


def make_example(rng: random.Random, world: str, task: str) -> dict:
    b = _Builder(rng=rng, world=world)
    if task in KINDS:
        prompt, resources = _single(b, task)
    else:
        prompt, resources = _combo(b, task)
    return {
        "task": task,
        "prompt": prompt,
        "spec": resources,
        "manifest": render(resources),
        "templates": sorted(set(b.templates)),
    }


def generate(split: str, n: int, seed: int, exclude: set[str] | None = None) -> list[dict]:
    """Generate ``n`` unique examples for ``split`` in {train, valid, test}.

    Tasks are cycled so every kind/combo is equally represented. Prompts in ``exclude`` (e.g. the
    training prompts, when building ``valid``) are skipped.
    """
    world = "test" if split == "test" else "train"
    rng = random.Random(f"{split}:{seed}")
    out: list[dict] = []
    seen: set[str] = set(exclude or ())
    attempts = 0
    while len(out) < n:
        attempts += 1
        if attempts > n * 50:
            raise RuntimeError(f"could not generate {n} unique {split} examples")
        task = TASKS[len(out) % len(TASKS)]
        ex = make_example(rng, world, task)
        if ex["prompt"] in seen:
            continue
        seen.add(ex["prompt"])
        ex["id"] = f"{split}-{len(out):05d}"
        ex["split"] = split
        out.append(ex)
    return out
