from k8sllm.resume import PartialReplies, fingerprint


def test_resume_keeps_matching_rows_and_survives_a_torn_line(tmp_path):
    p = tmp_path / "r" / "partial.jsonl"
    PartialReplies(p, "k1").add([{"id": "a", "reply": "x"}])
    with p.open("a") as f:
        f.write('\n{"id": "b", "rep')
    again = PartialReplies(p, "k1")
    assert list(again.rows) == ["a"]
    again.add([{"id": "c", "reply": "z"}])
    assert list(PartialReplies(p, "k1").rows) == ["a", "c"]
    assert PartialReplies(p, "k2").rows == {}


def test_fingerprint_depends_on_file_contents(tmp_path):
    f = tmp_path / "adapter"
    f.write_text("1")
    a = fingerprint("m", f)
    f.write_text("2")
    assert a != fingerprint("m", f)
