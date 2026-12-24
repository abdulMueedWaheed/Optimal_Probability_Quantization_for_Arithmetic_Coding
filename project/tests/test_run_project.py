"""Small live-demo fixtures that need neither the sibling repo nor model weights."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import run_project as demo


def test_huffman_example():
    assert demo.huffman_lengths([5, 2, 1]) == [1, 2, 2]
    assert demo.huffman_lengths([1, 1, 1, 1]) == [2, 2, 2, 2]


def test_demo(tmp_path, monkeypatch, capsys):
    class Tokenizer:
        vocabulary = list(range(256))

        @staticmethod
        def load(path):
            return Tokenizer()

        def encode(self, text):
            return list(text.encode())

        def decode(self, ids):
            return bytes(ids).decode()

    class Model:
        def __init__(self, **kwargs):
            pass

        def tokenize(self, text, add_bos):
            return list(text)

        def close(self):
            pass

    (tmp_path / "src").mkdir()
    (tmp_path / "src/bpe_tokenizer.py").touch()
    data = tmp_path / "data/encoded"
    data.mkdir(parents=True)
    np.arange(256, dtype=np.uint16).tofile(data / "train.bin")
    train = tmp_path / "sample.txt"
    train.write_text("اردو " * 20, encoding="utf-8")
    src = tmp_path / "demo.txt"
    original = "اردو\r\nABC🙂".encode()
    src.write_bytes(original)
    dest = tmp_path / "reports/out.md"
    monkeypatch.setitem(sys.modules, "bpe_tokenizer", SimpleNamespace(BPETokenizer=Tokenizer))
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=Model))
    monkeypatch.setattr(demo, "resolve_model", lambda _: "fixture")
    prompts = []

    def predict(model, ids):
        prompts.append(bytes(ids))
        return np.full(32, 1/32)

    monkeypatch.setattr(demo, "predict", predict)
    monkeypatch.setattr(sys, "argv", ["run_project.py", str(src), "--out", str(dest),
                                     "--llm-dir", str(tmp_path), "--train", str(train),
                                     "--samples", "2", "--bits", "16"])
    assert demo.main() == 0
    report = dest.read_text(encoding="utf-8")
    assert report == capsys.readouterr().out
    assert len(prompts) == 2 and prompts[-1] == original
    assert src.read_bytes() == original
    assert f"recovered all {len(original)} original bytes" in report
    assert "Huff − AC" in report and report.count("Lowest expected overhead") == 4
    assert "cannot represent this text" in report


def test_missing_resources(tmp_path, monkeypatch, capsys):
    src = tmp_path / "sample.txt"
    src.write_bytes(b"ABCD")
    dest = tmp_path / "report.md"
    monkeypatch.setattr(sys, "argv", ["run_project.py", str(src), "--out", str(dest),
                                     "--llm-dir", str(tmp_path), "--train", str(src),
                                     "--model", str(tmp_path / "missing.gguf")])
    assert demo.main() == 1
    report = dest.read_text(encoding="utf-8")
    assert report == capsys.readouterr().out
    assert "Incomplete tiers 2, 3" in report
    assert "packed ASCII 28 bits" in report


@pytest.mark.parametrize("contents", [b"", b"  ", b"\xff", b"valid"])
def test_invalid_input_or_overwrite(tmp_path, monkeypatch, contents):
    src = tmp_path / "input.md"
    src.write_bytes(contents)
    dest = src if contents == b"valid" else tmp_path / "out.md"
    monkeypatch.setattr(sys, "argv", ["run_project.py", str(src), "--out", str(dest)])
    with pytest.raises(SystemExit) as e:
        demo.main()
    assert e.value.code == 2
    assert src.read_bytes() == contents
