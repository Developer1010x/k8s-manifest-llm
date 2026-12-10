import pytest

from k8sllm import kubeconform


def pytest_collection_modifyitems(config, items):
    if kubeconform.available():
        return
    skip = pytest.mark.skip(reason="kubeconform binary not on PATH")
    for item in items:
        if "kubeconform" in item.keywords:
            item.add_marker(skip)
