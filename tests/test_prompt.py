from k8sllm.prompt import SYSTEM_PROMPT, build_messages, extract_yaml, training_record


def test_messages_zero_and_few_shot_share_system_prompt():
    zero = build_messages("make a pvc")
    few = build_messages("make a pvc", [("u1", "a1"), ("u2", "a2")])
    assert zero[0] == few[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert [m["role"] for m in few] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert zero[-1] == few[-1] == {"role": "user", "content": "make a pvc"}


def test_training_record_is_prompt_plus_target():
    rec = training_record("req", "kind: X\n")
    assert rec["messages"][:-1] == build_messages("req")
    assert rec["messages"][-1] == {"role": "assistant", "content": "kind: X\n"}


def test_extract_yaml_handles_fences_and_bare_yaml():
    assert extract_yaml("kind: A\n") == "kind: A"
    fenced = "Sure!\n```yaml\nkind: A\n```\nand\n```\nkind: B\n```\nDone."
    assert extract_yaml(fenced) == "kind: A\n---\nkind: B"
    assert extract_yaml("```yaml\nkind: A\n") == "kind: A"  # unterminated fence (max tokens)
