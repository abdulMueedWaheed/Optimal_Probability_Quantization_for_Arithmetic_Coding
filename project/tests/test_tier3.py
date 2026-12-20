import csv

import numpy as np
import pytest

from probe_tier3 import predict
from run.run_tier3 import load
from tests.test_scripts import run


def test_probe_text_restores_token_order(tmp_path):
    f = tmp_path / "probe.txt"
    f.write_text("# model: example\ntoken_id probability\n1 0.75\n0 0.25\n")
    p, meta = load(f)
    assert meta["model"] == "example"
    assert p.tolist() == [.25, .75]
    for invalid in ["0 .5\n0 .5", "0 .5\n2 .5", "0 .1\n1 .1", "0 nan"]:
        f.write_text(invalid)
        with pytest.raises(ValueError):
            load(f)


def test_full_softmax_uses_last_position():
    class Model:
        def n_ctx(self):
            return 10

        def reset(self):
            pass

        def eval(self, ids):
            self.scores = np.array([[0, 1], [1000, 1000], [1, 0]])

        def n_vocab(self):
            return 2

    np.testing.assert_allclose(predict(Model(), [1, 2]), [.5, .5])


def test_tier3_cached_pipeline(tmp_path):
    inputs = [tmp_path / f"{i}.npz" for i in range(2)]
    for i, file in enumerate(inputs):
        np.savez(file, p=[.75, .25], target=i)
    run("run/run_tier3.py", "--inputs", *inputs, "--bits", 2, 3, "--greedy-kmax", 2,
        "--out-dir", tmp_path)
    path = tmp_path / "tier3.csv"
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 14
    assert all(float(r["realized_excess_bits"]) == 0 for r in rows)
    run("analyze.py", "--tier3", path, "--out", tmp_path)
    assert (tmp_path / "figures/fig_tier3_overhead.png").is_file()
    assert "2 equally weighted" in (tmp_path / "summary.md").read_text()
