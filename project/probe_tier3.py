"""Extract a single full next-token distribution from a local Qwen GGUF."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path

import numpy as np

from runner_core import consistency_errors, run_group

MODEL = "qwen2.5:0.5b-base-q8_0"


def resolve_model(model):
    path = Path(model).expanduser()
    if path.is_file():
        return path
    name, _, tag = model.partition(":")
    if "/" in model or name in ("", ".", "..") or model.endswith(".gguf"):
        raise ValueError(f"GGUF file not found: {path}")
    roots = [Path.home() / ".ollama/models", Path("/var/lib/ollama/.ollama/models"),
             Path("/usr/share/ollama/.ollama/models")]
    if os.getenv("OLLAMA_MODELS"):
        roots.insert(0, Path(os.environ["OLLAMA_MODELS"]).expanduser())
    for root in roots:
        manifest = root / "manifests/registry.ollama.ai/library" / name / (tag or "latest")
        if not manifest.is_file():
            continue
        for layer in json.loads(manifest.read_text())["layers"]:
            if layer["mediaType"] == "application/vnd.ollama.image.model":
                blob = root / "blobs" / layer["digest"].replace(":", "-")
                if blob.is_file():
                    return blob
    raise ValueError(f"Cannot find {model}. Check 'ollama list' or pass a GGUF file path.")


def distribution(model, prompt):
    ids = model.tokenize(prompt.encode("utf-8"), add_bos=False)
    return ids, predict(model, ids)


def predict(model, ids):
    if not 1 <= len(ids) <= model.n_ctx():
        raise ValueError("provide a nonempty prompt within the context window")
    model.reset()
    model.eval(ids)
    logits = np.array(model.scores[len(ids) - 1], dtype=np.float64)
    if logits.shape != (model.n_vocab(),) or not np.isfinite(logits).all():
        raise ValueError("expected one finite score per model output")
    weights = np.exp(logits - logits.max())
    return weights / weights.sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL, help="installed Ollama name:tag or local GGUF file")
    ap.add_argument("--prompt", default="پاکستان کا دارالحکومت")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results/tier3/tier3_probe.npz",
                    help=".txt for ranked probabilities or .npz for the NumPy archive")
    args = ap.parse_args()
    if args.out.exists():
        ap.error(f"{args.out} exists. Choose a new --out filename.")
    if args.out.suffix.lower() not in (".txt", ".npz"):
        ap.error("use a .txt or .npz output filename")
    try:
        path = resolve_model(args.model)
    except (ValueError, OSError) as exc:
        ap.error(str(exc))
    try:
        from llama_cpp import Llama
    except ModuleNotFoundError as e:
        if e.name != "llama_cpp":
            raise
        ap.error("Install llama-cpp-python in the active virtual environment first.")
    with closing(Llama(model_path=str(path), n_ctx=128, n_batch=128, logits_all=True, verbose=False)) as model:
        ids, p = distribution(model, args.prompt)
    print(f"{len(ids)} prompt tokens, {len(p):,} outputs, probability sum {p.sum():.12f}")
    print(f"Top 20 mass {np.sort(p)[-20:].sum():.4%}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.suffix.lower() == ".txt":
        with args.out.open("x", encoding="utf-8") as fh:
            fh.write(f"# model: {args.model}\n# prompt: {json.dumps(args.prompt, ensure_ascii=False)}\n")
            fh.write("token_id\tprobability\n")
            for i in np.argsort(-p):
                fh.write(f"{i}\t{p[i]:.17g}\n")
    else:
        with args.out.open("xb") as fh:
            np.savez(fh, p=p, prompt=args.prompt, ids=ids, model_path=str(path))
    print(f"Saved {args.out}")
    rows, overheads = run_group(p.tolist(), 2**18, ["greedy", "threshold"], 1, 18)
    errors = [r["error"] for r in rows if r["error"]] + consistency_errors(overheads)
    if errors:
        raise RuntimeError(errors)
    print("18-bit KL overhead (bits per token)", overheads)


if __name__ == "__main__":
    main()
