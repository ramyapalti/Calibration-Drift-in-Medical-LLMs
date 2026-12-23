import pytest
from medcal.data import normalize_medqa, normalize_medmcqa


def test_medqa_answer_text():
    row = {"question": "q", "choices": ["A. Alpha", "B. Beta", "C. Gamma", "D. Delta"], "answer": ["Gamma"]}
    assert normalize_medqa(row)["label"] == 2


def test_medqa_letter_answer():
    row = {"question": "q", "choices": ["Alpha", "Beta", "Gamma", "Delta"], "answer": ["D"]}
    assert normalize_medqa(row)["label"] == 3


def test_medqa_ambiguous_answer_fails():
    with pytest.raises(ValueError):
        normalize_medqa({"question":"q", "choices":["x","x","y","z"], "answer":["x"]})


def test_medmcqa_cop_zero_indexed():
    row = {"id":"1", "question":"q", "opa":"A", "opb":"B", "opc":"C", "opd":"D", "cop":1}
    assert normalize_medmcqa(row)["label"] == 1


def test_load_examples_skip_invalid(monkeypatch):
    import sys, types
    from medcal.data import load_examples
    rows = [{"question": "q", "choices": ["a", "b", "c", "d"], "answer": ["b"]},
            {"question": "q", "choices": ["x", "x", "y", "z"], "answer": ["x"]},   # ambiguous
            {"question": "q", "choices": ["a", "b", "c", "d"], "answer": ["d"]}]

    class FakeDS(list):
        def select(self, idx):
            return FakeDS(self[i] for i in idx)

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=lambda *a, **k: FakeDS(rows)))
    with pytest.raises(ValueError):
        load_examples("medqa", "train")
    kept = load_examples("medqa", "train", skip_invalid=True)
    assert [e["label"] for e in kept] == [1, 3]
    assert [e["id"] for e in kept] == ["0", "2"]   # ids keep the source row index
