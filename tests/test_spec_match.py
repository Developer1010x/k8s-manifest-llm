"""Spec matcher on hand-written manifests: equivalent spellings pass, real mistakes fail."""

import yaml

from k8sllm.spec_match import match, parse_quantity, qty_equal

DEPLOY_SPEC = {
    "kind": "Deployment",
    "name": "shop",
    "namespace": "web",
    "image": "nginx:1.27",
    "replicas": 3,
    "port": 8080,
    "env": {"MODE": "prod"},
    "resources": {
        "cpu_request": "250m",
        "cpu_limit": "1",
        "memory_request": "256Mi",
        "memory_limit": "1Gi",
    },
    "probes": {"path": "/healthz"},
    "hardened": True,
    "labels": {"team": "a"},
}

# Written by hand, deliberately *not* in the generator's house style: different label key,
# quantities spelled differently, pod-level runAsNonRoot, extra fields.
GOOD_DEPLOY = """
apiVersion: apps/v1
kind: Deployment
metadata:
  name: shop
  namespace: web
  labels: {app: shop, team: a}
spec:
  replicas: 3
  selector: {matchLabels: {app: shop}}
  template:
    metadata:
      labels: {app: shop, team: a}
    spec:
      securityContext: {runAsNonRoot: true}
      containers:
        - name: web
          image: nginx:1.27
          ports: [{containerPort: 8080, name: http}]
          env: [{name: MODE, value: "prod"}]
          resources:
            requests: {cpu: 0.25, memory: 268435456}
            limits: {cpu: 1000m, memory: 1024Mi}
          livenessProbe: {httpGet: {path: /healthz, port: http}}
          readinessProbe: {httpGet: {path: /healthz, port: 8080}}
          securityContext:
            allowPrivilegeEscalation: false
            readOnlyRootFilesystem: true
            capabilities: {drop: [all]}
"""


def _failed(text, spec):
    docs = list(yaml.safe_load_all(text))
    return {c["check"] for c in match(docs, spec) if not c["ok"]}


def test_quantities():
    assert parse_quantity("250m") == 0.25
    assert qty_equal("1Gi", "1024Mi") and qty_equal(1, "1000m")
    assert not qty_equal("1G", "1Gi")
    assert parse_quantity("lots") is None and parse_quantity(True) is None


def test_good_handwritten_deployment_passes_everything():
    assert _failed(GOOD_DEPLOY, [DEPLOY_SPEC]) == set()


def test_each_mistake_is_attributed_to_its_check():
    cases = {
        "replicas: 3": ("replicas: 2", "replicas"),
        "image: nginx:1.27": ("image: nginx:latest", "image"),
        "namespace: web": ("namespace: default", "namespace"),
        "containerPort: 8080": ("containerPort: 80", "port"),
        'value: "prod"': ('value: "dev"', "env"),
        "limits: {cpu: 1000m": ("limits: {cpu: 2", "resource_values"),
        "readOnlyRootFilesystem: true": ("readOnlyRootFilesystem: false", "security_context"),
        "path: /healthz, port: 8080": ("path: /ready, port: 8080", "probe_path"),
        "labels: {app: shop, team: a}\nspec": ("labels: {app: shop}\nspec", "labels"),
    }
    for old, (new, check) in cases.items():
        assert old in GOOD_DEPLOY, old
        assert _failed(GOOD_DEPLOY.replace(old, new, 1), [DEPLOY_SPEC]) == {check}, check


def test_missing_probe_fails_both_value_and_bp_check():
    text = GOOD_DEPLOY.replace(
        "          readinessProbe: {httpGet: {path: /healthz, port: 8080}}\n", ""
    )
    assert _failed(text, [DEPLOY_SPEC]) == {"probe_path", "probes_complete"}


def test_missing_document_fails_all_its_checks():
    spec = [
        DEPLOY_SPEC,
        {
            "kind": "Service",
            "name": "shop",
            "type": "ClusterIP",
            "port": 80,
            "target_port": 8080,
            "selector": "shop",
        },
    ]
    docs = list(yaml.safe_load_all(GOOD_DEPLOY))
    res = match(docs, spec)
    assert all(c["ok"] for c in res if c["resource"] == 0)
    assert not any(c["ok"] for c in res if c["resource"] == 1)


def test_service_selector_is_key_agnostic_and_target_port_defaults():
    spec = {
        "kind": "Service",
        "name": "api",
        "type": "ClusterIP",
        "port": 80,
        "target_port": 80,
        "selector": "api",
    }
    good = (
        "apiVersion: v1\nkind: Service\nmetadata: {name: api}\n"
        "spec: {selector: {app: api}, ports: [{port: 80}]}"
    )
    assert _failed(good, [spec]) == set()
    assert _failed(good.replace("app: api", "app: web"), [spec]) == {"selector"}
    assert _failed(good + "\n", [{**spec, "type": "NodePort"}]) == {"type"}


def test_cronjob_schedule_and_command_forms():
    spec = {
        "kind": "CronJob",
        "name": "b",
        "schedule": "*/5 * * * *",
        "image": "alpine:3",
        "command": "sh -c 'echo hi'",
    }
    tmpl = """apiVersion: batch/v1
kind: CronJob
metadata: {{name: b}}
spec:
  schedule: "{sched}"
  jobTemplate:
    spec:
      template:
        spec:
          restartPolicy: OnFailure
          containers: [{{name: b, image: alpine:3, {cmd}}}]
"""
    split = 'command: [sh], args: ["-c", "echo hi"]'
    assert _failed(tmpl.format(sched="*/5  *  * * *", cmd=split), [spec]) == set()
    assert (
        _failed(tmpl.format(sched="*/5 * * * *", cmd='command: [sh, -c, "echo hi"]'), [spec])
        == set()
    )
    assert _failed(tmpl.format(sched="*/10 * * * *", cmd=split), [spec]) == {"schedule"}
    assert _failed(tmpl.format(sched="*/5 * * * *", cmd="command: [echo, hi]"), [spec]) == {
        "command"
    }


def test_hpa_networkpolicy_pvc_ingress_secret():
    hpa = {
        "kind": "HorizontalPodAutoscaler",
        "name": "h",
        "target": "web",
        "min_replicas": 2,
        "max_replicas": 9,
        "cpu_percent": 70,
    }
    v1 = (
        "apiVersion: autoscaling/v1\nkind: HorizontalPodAutoscaler\nmetadata: {name: h}\n"
        "spec: {scaleTargetRef: {kind: Deployment, name: web}, minReplicas: 2, maxReplicas: 9,"
        " targetCPUUtilizationPercentage: 70}"
    )
    assert _failed(v1, [hpa]) == set()
    assert _failed(v1.replace("maxReplicas: 9", "maxReplicas: 10"), [hpa]) == {"max_replicas"}

    pol = {"kind": "NetworkPolicy", "name": "p", "app": "db", "from_app": "api", "port": 5432}
    np = (
        "apiVersion: networking.k8s.io/v1\nkind: NetworkPolicy\nmetadata: {name: p}\nspec:\n"
        "  podSelector: {matchLabels: {role: db}}\n"
        "  ingress: [{from: [{podSelector: {matchLabels: {role: api}}}],"
        " ports: [{port: 5432}]}]"
    )
    assert _failed(np, [pol]) == set()
    assert _failed(np.replace("role: api", "role: web"), [pol]) == {"from_selector"}

    pvc = {
        "kind": "PersistentVolumeClaim",
        "name": "c",
        "storage": "10Gi",
        "access_mode": "ReadWriteMany",
    }
    claim = (
        "apiVersion: v1\nkind: PersistentVolumeClaim\nmetadata: {name: c}\n"
        "spec: {accessModes: [ReadWriteOnce], resources: {requests: {storage: 10Gi}}}"
    )
    assert _failed(claim, [pvc]) == {"access_mode"}

    sec = {"kind": "Secret", "name": "s", "keys": ["A", "B"]}
    assert _failed("apiVersion: v1\nkind: Secret\nmetadata: {name: s}\ndata: {A: eA==}", [sec]) == {
        "keys"
    }

    ing = {
        "kind": "Ingress",
        "name": "i",
        "host": "a.b",
        "path": "/",
        "service": "web",
        "service_port": 80,
        "ingress_class": "nginx",
    }
    old_style = (
        "apiVersion: networking.k8s.io/v1\nkind: Ingress\nmetadata:\n  name: i\n"
        "  annotations: {kubernetes.io/ingress.class: nginx}\nspec:\n  rules:\n"
        "  - host: a.b\n    http: {paths: [{path: /, pathType: Prefix, backend:"
        " {service: {name: web, port: {number: 80}}}}]}"
    )
    assert _failed(old_style, [ing]) == set()


def test_wrong_kind_and_non_mapping_output():
    spec = {"kind": "ConfigMap", "name": "c", "data": {"A": "1"}}
    assert "kind" in _failed("apiVersion: v1\nkind: Secret\nmetadata: {name: c}", [spec])
    assert match(["just a string"], [spec])[0]["ok"] is False


def test_malformed_structures_fail_without_crashing():
    for bad in ("nope", ["x"], 3, None, {"spec": ["x"], "template": "y", "containers": "z"}):
        for field in ("metadata", "spec"):
            doc = {**yaml.safe_load(GOOD_DEPLOY), field: bad}
            assert not all(c["ok"] for c in match([doc], [DEPLOY_SPEC]))
    for key in ("securityContext", "resources", "env", "ports", "livenessProbe"):
        for bad in ("nope", ["x"], 3):
            doc = yaml.safe_load(GOOD_DEPLOY)
            doc["spec"]["template"]["spec"]["containers"][0][key] = bad
            assert not all(c["ok"] for c in match([doc], [DEPLOY_SPEC]))


def test_configmap_keys_may_be_loaded_one_by_one():
    cm = {"kind": "ConfigMap", "name": "c", "data": {"A": "1", "B": "2"}}
    dep = {"kind": "Deployment", "name": "d", "image": "i:1", "replicas": 1, "port": 80}
    dep["env_from_configmap"] = "c"

    def failed(env):
        docs = [
            {"kind": "ConfigMap", "metadata": {"name": "c"}, "data": {"A": "1", "B": "2"}},
            {
                "kind": "Deployment",
                "metadata": {"name": "d"},
                "spec": {
                    "replicas": 1,
                    "template": {
                        "spec": {
                            "containers": [
                                {"image": "i:1", "ports": [{"containerPort": 80}], "env": env}
                            ]
                        }
                    },
                },
            },
        ]
        return [c["check"] for c in match(docs, [cm, dep]) if not c["ok"]]

    def ref(key):
        return {"name": key, "valueFrom": {"configMapKeyRef": {"name": "c", "key": key}}}

    assert failed([ref("A"), ref("B")]) == []
    assert failed([ref("A")]) == ["env_from_configmap"]
    assert failed([{"name": "A", "value": "1"}]) == ["env_from_configmap"]
