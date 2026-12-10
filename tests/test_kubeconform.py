import pytest

from k8sllm import kubeconform
from k8sllm.generator import generate

pytestmark = pytest.mark.kubeconform


def test_every_generated_kind_validates_against_pinned_schemas():
    rows = generate("test", 28, seed=0)
    res = kubeconform.validate_many({e["id"]: e["manifest"] for e in rows})
    assert all(r["ok"] for r in res.values()), {k: v for k, v in res.items() if not v["ok"]}


def test_failures():
    cases = {
        "missing_selector": "apiVersion: apps/v1\nkind: Deployment\nmetadata: {name: x}\n"
        "spec: {replicas: 1}",
        "string_replicas": "apiVersion: apps/v1\nkind: Deployment\nmetadata: {name: x}\n"
        "spec: {replicas: '2', selector: {matchLabels: {a: b}}, template: "
        "{metadata: {labels: {a: b}}, spec: {containers: [{name: c, image: i}]}}}",
        "unknown_field_strict": "apiVersion: v1\nkind: ConfigMap\nmetadata: {name: x}\n"
        "data: {a: b}\nspec: {}",
        "int_env_value": "apiVersion: v1\nkind: Pod\nmetadata: {name: x}\nspec: {containers: "
        "[{name: c, image: i, env: [{name: A, value: 1}]}]}",
        "old_api": "apiVersion: extensions/v1beta1\nkind: Ingress\nmetadata: {name: x}\nspec: {}",
        "empty": "",
        "prose": "Here is the manifest you asked for.",
        "broken_yaml": "kind: [unclosed",
    }
    res = kubeconform.validate_many(cases)
    assert not any(r["ok"] for r in res.values()), {k for k, v in res.items() if v["ok"]}
    assert res["missing_selector"]["errors"]


def test_one_bad_doc_fails_the_file():
    good = generate("train", 1, seed=0)[0]["manifest"]
    assert kubeconform.validate(good)["ok"]
    bad = good + "---\napiVersion: v1\nkind: Service\nmetadata: {name: s}\nspec: {ports: 80}\n"
    assert not kubeconform.validate(bad)["ok"]
