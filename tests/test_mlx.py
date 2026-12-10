"""Needs Apple Silicon, MLX and the downloaded base model: excluded from CI with -m 'not mlx'."""

import pytest

pytestmark = pytest.mark.mlx


@pytest.fixture(scope="module")
def tokenizer():
    pytest.importorskip("mlx_lm")
    from pathlib import Path

    from huggingface_hub import snapshot_download
    from mlx_lm.utils import load_tokenizer

    from scripts.evaluate import BASE_MODEL, BASE_REVISION

    return load_tokenizer(Path(snapshot_download(BASE_MODEL, revision=BASE_REVISION)))


def test_chat_template_and_loss_mask(tokenizer):
    from mlx_lm.tuner.datasets import ChatDataset

    from k8sllm.prompt import training_record

    rec = training_record("Create a PVC named x requesting 1Gi.", "apiVersion: v1\nkind: X\n")
    text = tokenizer.apply_chat_template(rec["messages"], tokenize=False)
    assert text.count("<|im_start|>") == 3 and "<|im_start|>system" in text
    tokens, offset = ChatDataset([rec], tokenizer, mask_prompt=True).process(rec)
    target = tokenizer.decode(tokens[offset:])
    # everything before `offset` is masked out of the loss; what remains is the manifest
    assert target.startswith("apiVersion: v1\nkind: X")
    assert "Create a PVC" not in target
