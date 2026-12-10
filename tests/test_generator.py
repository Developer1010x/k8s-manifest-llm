from collections import Counter

import yaml

from k8sllm.generator import TASKS, generate
from k8sllm.render import PLACEHOLDER
from k8sllm.spec_match import match


def test_same_seed_same_data():
    assert generate("train", 60, seed=3) == generate("train", 60, seed=3)


def test_different_seed_different_data():
    a = [e["prompt"] for e in generate("train", 60, seed=3)]
    b = [e["prompt"] for e in generate("train", 60, seed=4)]
    assert a != b


def test_tasks_are_balanced_and_prompts_unique():
    rows = generate("train", len(TASKS) * 5, seed=0)
    assert Counter(e["task"] for e in rows) == {t: 5 for t in TASKS}
    assert len({e["prompt"] for e in rows}) == len(rows)


def test_every_reference_satisfies_its_own_spec():
    for split in ("train", "test"):
        for e in generate(split, 280, seed=11):
            docs = list(yaml.safe_load_all(e["manifest"]))
            failed = [c for c in match(docs, e["spec"]) if not c["ok"]]
            assert not failed, (e["prompt"], failed)


def test_reference_kinds_match_task():
    for e in generate("test", 70, seed=1):
        kinds = [d["kind"] for d in yaml.safe_load_all(e["manifest"])]
        expected = e["task"].replace("HPA", "HorizontalPodAutoscaler").split("+")
        assert kinds == expected


def test_secrets_only_hold_placeholders():
    for e in generate("train", 280, seed=2):
        for d in yaml.safe_load_all(e["manifest"]):
            if d["kind"] == "Secret":
                assert set(d["stringData"].values()) == {PLACEHOLDER}
                assert "data" not in d


def test_prompt_mentions_every_requested_name():
    for e in generate("test", 140, seed=5):
        for r in e["spec"]:
            assert r["name"] in e["prompt"] or r["kind"] == "Service"
