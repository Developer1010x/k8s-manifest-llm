"""The held-out test set must not be solvable by recalling training strings."""

import json
from pathlib import Path

import pytest
import yaml

from k8sllm.generator import PHRASES, POOLS, TASKS, generate

ROOT = Path(__file__).resolve().parent.parent
# API enums are legitimately shared: a model must learn "NodePort", not a new spelling of it.
# The empty name suffix is shared too; names stay disjoint because the stems are.
SHARED_ENUMS = {"svc_type", "concurrency", "access_mode", "name_suffix"}


@pytest.fixture(scope="module")
def splits():
    n = len(TASKS)
    train = generate("train", n * 160, 0)
    valid = generate("valid", n * 8, 0, exclude={e["prompt"] for e in train})
    test = generate("test", n * 12, 0)
    ood = yaml.safe_load((ROOT / "data" / "ood.yaml").read_text())
    return train, valid, test, ood


def _names(rows):
    return {r["name"] for e in rows for r in e["spec"]}


def test_value_pools_are_disjoint():
    for key, train_vals in POOLS["train"].items():
        if key in SHARED_ENUMS:
            continue
        overlap = set(map(str, train_vals)) & set(map(str, POOLS["test"][key]))
        assert not overlap, f"pool {key!r} shares {overlap}"


def test_phrasing_templates_are_disjoint():
    for key, sets in PHRASES.items():
        assert not set(sets["train"]) & set(sets["test"]), key


def test_no_prompt_overlap(splits):
    train, valid, test, ood = splits
    p = [{e["prompt"] for e in s} for s in (train, valid, test, ood)]
    assert not p[0] & p[1]
    assert not (p[0] | p[1]) & p[2]
    assert not (p[0] | p[1] | p[2]) & p[3]


def test_no_resource_name_overlap(splits):
    train, _, test, ood = splits
    assert not _names(train) & _names(test)
    assert not _names(train) & _names(ood)


def test_test_examples_use_only_test_templates(splits):
    train, _, test, _ = splits
    train_t = {t for e in train for t in e["templates"]}
    test_t = {t for e in test for t in e["templates"]}
    assert train_t and test_t and not train_t & test_t
    assert all(".test." in t for t in test_t)


def test_built_files_have_no_leak():
    """If `make data` has been run, check the files on disk too."""
    ex = ROOT / "data" / "examples"
    if not (ex / "train.jsonl").exists():
        pytest.skip("run `make data` first")
    load = lambda p: {json.loads(x)["prompt"] for x in p.read_text().splitlines()}  # noqa: E731
    train = load(ex / "train.jsonl") | load(ex / "valid.jsonl")
    assert not train & load(ex / "eval.jsonl")
