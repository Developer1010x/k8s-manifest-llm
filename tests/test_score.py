import pytest

from k8sllm.generator import generate
from k8sllm.score import score_examples, summarise


@pytest.mark.kubeconform
def test_reference_scores_perfectly_and_fences_are_tolerated():
    rows = generate("test", 28, seed=9)
    replies = [
        e["manifest"] if i % 2 else f"```yaml\n{e['manifest']}```" for i, e in enumerate(rows)
    ]
    s = summarise(score_examples(rows, replies))
    assert s["overall"]["all"]["rate"] == 1.0
    assert s["fenced_replies"]["n"] == 14


@pytest.mark.kubeconform
def test_garbage_scores_zero():
    rows = generate("test", 14, seed=9)
    s = summarise(score_examples(rows, ["I cannot help with that."] * len(rows)))
    assert s["overall"]["parse"]["n"] == 0 and s["overall"]["all"]["n"] == 0
    assert all(v["n"] == 0 for v in s["checks"].values())
