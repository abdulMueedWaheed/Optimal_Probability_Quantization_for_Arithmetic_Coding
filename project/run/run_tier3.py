"""Evaluate full next-token distributions from probe files or sampled Urdu documents."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, nullcontext
import json
import math
from pathlib import Path
import platform
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from checks import check_probability_distribution
from probe_tier3 import MODEL, predict, resolve_model
from runner_core import QUANTIZERS, consistency_errors, git_commit, run_group


def extract(test, model_name, samples, seed, cache):
    import llama_cpp
    path = resolve_model(model_name)
    docs = [d.strip() for d in test.read_text(encoding="utf-8").split("<|endoftext|>") if d.strip()]
    rng = random.Random(seed)
    indices = list(range(len(docs)))
    rng.shuffle(indices)
    cache.mkdir(parents=True, exist_ok=True)
    files = []
    with closing(llama_cpp.Llama(model_path=str(path), n_ctx=128, n_batch=128,
                                 logits_all=True, verbose=False)) as model:
        for doc in indices:
            tokens = model.tokenize(docs[doc].encode(), add_bos=False)
            if len(tokens) <= 64:
                continue
            pos = rng.randrange(64, len(tokens))
            ids = tokens[pos-64:pos]
            p = predict(model, ids)
            file = cache / f"context_{len(files):03d}.npz"
            with file.open("xb") as fh:
                np.savez(fh, p=p, doc=doc, pos=pos, target=tokens[pos], ids=ids,
                         model=path.name, version=llama_cpp.__version__)
            files.append(file)
            print(f"Extracted {len(files)}/{samples}", flush=True)
            if len(files) == samples:
                return files
    raise ValueError("too few documents with at least 65 tokens")


def load(path):
    info = dict(doc=None, pos=None, target=None, model="", version="")
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            p = data["p"].astype(float)
            for key in info:
                if key in data:
                    info[key] = data[key].item()
            if "model_path" in data:
                info["model"] = Path(str(data["model_path"])).name
    else:
        # Probe text is sorted by probability. Restore token order before tie breaking.
        rows = {}
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("# model:"):
                    info["model"] = line.partition(":")[2].strip()
                if line.startswith("#") or line.startswith("token_id") or not line.strip():
                    continue
                token, value = line.split()
                i = int(token)
                if i in rows:
                    raise ValueError("duplicate token ID")
                rows[i] = float(value)
        if sorted(rows) != list(range(len(rows))):
            raise ValueError("expected consecutive token IDs starting at zero")
        p = np.array([rows[i] for i in range(len(rows))])
    if p.ndim != 1:
        raise ValueError("expected a probability vector")
    check_probability_distribution(p)
    y = info["target"]
    if y is not None and (not 0 <= y < len(p) or p[y] <= 0):
        raise ValueError("invalid target or zero target probability")
    return p, info


def measure(job):
    path, bits, names, cap = job
    p, info = load(path)
    if 2**min(bits) < len(p):
        raise ValueError("precision too small for vocabulary")
    y = info["target"]
    common = dict(tier=3, context_id=path.name, sigma=len(p), **info,
                  top20_mass=float(np.sort(p)[-20:].sum()),
                  model_bits=-math.log2(p[y]) if y is not None else None)
    result = []
    for k in bits:
        M = 1 << k
        rows, values, tables = run_group(p.tolist(), M, names, 1, cap, return_f=True)
        errors = consistency_errors(values)
        for row in rows:
            f = tables.get(row["quantizer"])
            realized = math.log2(p[y] * M / f[y]) if y is not None and f else None
            row["error"] = row["error"] or ", ".join(errors)
            result.append(dict(**common, bits=k, M=M, **row, realized_excess_bits=realized))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--inputs", nargs="+", type=Path, help="probe .txt or cached .npz distributions")
    source.add_argument("--test", type=Path, help="extract contexts from a document-delimited Urdu file")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bits", type=int, nargs="+", default=[18, 20, 22])
    ap.add_argument("--greedy-kmax", type=int, default=18)
    ap.add_argument("--quantizers", nargs="+", choices=QUANTIZERS, default=list(QUANTIZERS))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/tier3")
    ap.add_argument("--label", default="tier3")
    args = ap.parse_args()
    if min(args.samples, args.workers, *args.bits) < 1 or max(args.bits) > 46:
        ap.error("use positive samples and workers, and precision between 1 and 46")
    if len(set(args.bits)) != len(args.bits) or len(set(args.quantizers)) != len(args.quantizers):
        ap.error("duplicate precision or quantizer")
    if args.quantizers == ["greedy"] and max(args.bits) > args.greedy_kmax:
        ap.error("greedy cap below requested precision")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{args.label}.csv"
    meta = out.with_suffix(".meta.json")
    if out.exists() or meta.exists():
        ap.error("output exists, choose a different --label")
    files = args.inputs or extract(args.test, args.model, args.samples, args.seed,
                                   args.out_dir / (args.label + "_contexts"))
    if len({f.name for f in files}) != len(files):
        ap.error("input filenames must be unique")
    jobs = [(f, args.bits, args.quantizers, args.greedy_kmax) for f in files]
    rows = []
    executor = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else nullcontext()
    with executor as pool:
        for group in (pool.map(measure, jobs) if pool else map(measure, jobs)):
            rows.extend(group)
            print(f"Measured {group[0]['context_id']}", flush=True)
    if len({(r["sigma"], r["model"]) for r in rows}) != 1:
        ap.error("run different vocabularies or models separately")
    with out.open("x", newline="") as fh:
        writer = csv.DictWriter(fh, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    errors = sum(bool(r["error"]) for r in rows)
    meta.write_text(json.dumps(dict(args=vars(args), git_commit=git_commit(), python=platform.python_version(),
                                    contexts=len(files), error_rows=errors), indent=2, default=str))
    print(f"{len(rows)} measurements, {errors} errors -> {out}")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
