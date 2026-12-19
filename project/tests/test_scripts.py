"""End-to-end checks of the command-line scripts on tiny inputs (a few seconds in total)."""
import subprocess
import sys
from pathlib import Path
 
import pandas as pd
import pytest
 
ROOT = Path(__file__).resolve().parents[1]
DELIM = "<|endoftext|>"
 
 
def run(*args, cwd=ROOT):
    r = subprocess.run([sys.executable, *map(str, args)], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    return r.stdout
 
 
def write_corpus(path, n_docs, seed):
    import random
    rng = random.Random(seed)
    words = ["ایک", "جملہ", "دستاویز", "پاکستان", "کتاب", "شہر", "کھیل", "خبر", "اسکول", "دریا", "پہاڑ", "موسم"]
    docs = ["\n".join(" ".join(rng.choices(words, k=rng.randint(3, 9))) + "۔" for _ in range(rng.randint(1, 4)))
            for _ in range(n_docs)]
    Path(path).write_text(f"\n\n{DELIM}\n\n".join(docs) + f"\n\n{DELIM}\n", encoding="utf-8")
    return docs
 
 
def test_sample_train_streams_samples_and_drops_overlapping_documents(tmp_path):
    shared = "یہ ایک بہت لمبی لائن ہے جو دوسری فائل میں بھی موجود ہے اور اسے ہٹانا ہے"
    (tmp_path / "train.txt").write_text(
        "\n\n".join(f"{'doc %d ' % i}{'x' * 40}\n\n{DELIM}" for i in range(300)) + f"\n\nleak\n{shared}\n{DELIM}inline{DELIM}\n",
        encoding="utf-8")
    (tmp_path / "val.txt").write_text(f"{shared}\n{DELIM}\n", encoding="utf-8")
    out = run("sample_train.py", "--train", tmp_path / "train.txt", "--out", tmp_path / "s.txt", "--max-mb", "100",
              "--exclude", tmp_path / "val.txt")
    text = (tmp_path / "s.txt").read_text(encoding="utf-8")
    assert shared not in text and "dropped 1 " in out                 # fraction 1.0 keeps everything except the leak
    assert "inline" in text and text.count(DELIM) == 301              # inline marker is split correctly
 
 
def test_sample_train_is_deterministic_for_a_seed(tmp_path):
    (tmp_path / "t.txt").write_text("\n\n".join(f"document number {i} " + "y" * 50 + f"\n{DELIM}" for i in range(500)), encoding="utf-8")
    for name, seed in (("a", 1), ("b", 1), ("c", 2)):
        run("sample_train.py", "--train", tmp_path / "t.txt", "--out", tmp_path / f"{name}.txt", "--max-mb", "0.01", "--seed", seed)
    a, b, c = [(tmp_path / f"{n}.txt").read_text() for n in "abc"]
    assert a == b and a != c
 
 
def test_pipeline_tier0_tier1_and_analysis_end_to_end(tmp_path):
    res = tmp_path / "results"
    run("run_tier0.py", "--preset", "quick", "--sigmas", 2, 16, "--kmax", 9, "--instances", 2, "--label", "t0", "--out-dir", res)
    write_corpus(tmp_path / "val.txt", 80, 1)
    write_corpus(tmp_path / "test.txt", 40, 2)
    run("run_tier1.py", "--val", tmp_path / "val.txt", "--test", tmp_path / "test.txt", "--orders", 1, "--kmax", 8,
        "--max-contexts", 30, "--label", "t1", "--out-dir", res)
    t1 = pd.read_csv(res / "t1.csv")
    assert t1["error"].isna().all() and (t1["weight"] > 0).all()
    run("analyze.py", "--tier0", res / "t0.csv", "--tier1", res / "t1.csv", "--out", tmp_path / "an", "--n-boot", 20, "--sigma", 16)
    summary = (tmp_path / "an" / "summary.md").read_text()
    assert "## Tier 0" in summary and "## Tier 1" in summary
    for name in ("fig_overhead_vs_M", "fig_local_slope", "fig_runtime", "fig_tier1_overhead"):
        assert (tmp_path / "an" / "figures" / f"{name}.png").stat().st_size > 5000
    for name in ("tier0_slopes", "tier0_heuristics", "tier1_summary", "tier1_worst_contexts"):
        assert (tmp_path / "an" / "tables" / f"{name}.csv").exists()
 
 
def test_tier1_with_a_separate_training_file(tmp_path):
    res = tmp_path / "results"
    write_corpus(tmp_path / "val.txt", 40, 1)
    write_corpus(tmp_path / "test.txt", 40, 2)
    write_corpus(tmp_path / "train.txt", 120, 3)
    out = run("run_tier1.py", "--val", tmp_path / "val.txt", "--test", tmp_path / "test.txt", "--train", tmp_path / "train.txt",
              "--orders", 1, "--kmax", 8, "--max-contexts", 20, "--label", "t1", "--out-dir", res)
    assert "counting: 120 documents" in out and "tuning: 40 documents" in out
 
 
def test_tier1_columns_split_the_realized_excess_and_the_diagnostic_runs(tmp_path):
    res = tmp_path / "results"
    write_corpus(tmp_path / "val.txt", 80, 1)
    write_corpus(tmp_path / "test.txt", 40, 2)
    common = ["--val", tmp_path / "val.txt", "--test", tmp_path / "test.txt"]
    run("run_tier1.py", *common, "--orders", 1, "--kmax", 8, "--max-contexts", 30, "--label", "t1", "--out-dir", res)
    t1 = pd.read_csv(res / "t1.csv")
    assert {"excess_rare_bits", "excess_common_bits", "n_rare_obs"} <= set(t1.columns)
    ok = t1[t1["error"].isna()]
    assert (ok["excess_rare_bits"] + ok["excess_common_bits"] - ok["excess_bits_total"]).abs().max() < 1e-6
    # the clamped part does not depend on the quantizer: every quantizer gives a clamped symbol exactly one tick
    one = ok[(ok["context_id"] == 0) & (ok["M"] == ok["M"].max())]
    assert one["excess_rare_bits"].nunique() == 1
 
    out = run("diagnose_tier1.py", *common, "--order", 1, "--M", 64, 256, 4096, "--top", 2, "--rows", 5,
              "--label", "diag", "--out-dir", res)
    md = (res / "diag.md").read_text(encoding="utf-8")
    assert "Part 1" in md and "Part 2" in md and "Part 3" in md and "optimal" in md
    run("analyze.py", "--tier1", res / "t1.csv", "--out", tmp_path / "an")
    assert (tmp_path / "an" / "figures" / "fig_tier1_heuristics.png").exists()
 