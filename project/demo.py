"""Local, offline classroom demo. Run with python -m streamlit run project/demo.py."""
from pathlib import Path
import math
import sys

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from arithmetic import decode, encode
from quantizers import brute_force_quantizer
from runner_core import QUANTIZERS, overhead_bits, run_group
from run.run_tier2 import smooth
from run.run_tier3 import load

RESULTS = ROOT / "results"
METHODS = {"naive": "Naive", "largest_remainder": "Largest remainder",
           "greedy": "Greedy", "threshold": "Threshold"}
ACCENT = "#FF7272"
# Background and label colors for A, B, C and unassigned ticks.
TICK_COLORS = {
    "A": ("#DF2531", "#FFFFFF"),
    "B": (ACCENT, "#DF253188"),
    "C": ("#FFC7C1", "#361A20"),
    "·": ("#322D30", "#D6C3C6"),
}
SYMBOLS = "ABC"
EXAMPLES = {"The last tick": (75, 20, 5), "Exact fractions": (50, 25, 25),
            "Rare symbols": (98, 1, 1), "Equal weights": (1, 1, 1)}


def metrics(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value, border=True)


def allocate(p, total, step):
    f = [1] * len(p)
    for i in range(total - len(p) + 1):
        gains = [pi * math.log1p(1 / n) / math.log(2) for pi, n in zip(p, f)]
        winner = max(range(len(p)), key=gains.__getitem__)
        if i == step:
            return f, gains, winner
        f[winner] += 1


def reset_weights():
    for key, weight in zip(SYMBOLS, EXAMPLES[st.session_state.example]):
        st.session_state[key] = weight
    st.session_state.bits = 3
    st.session_state.step = 4


def change_bits():
    st.session_state.step = (1 << st.session_state.bits) - 4


def move(step):
    st.session_state.step = step


def lab():
    st.subheader("Who gets the next tick?")
    st.caption("LIVE CALCULATION   /   Start with one tick per symbol. Each extra tick goes where it saves the most bits.")
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.selectbox("Example", list(EXAMPLES), key="example", on_change=reset_weights)
        if "A" not in st.session_state:
            reset_weights()
        weights = [st.slider(f"Weight of {letter}", 0, 100, key=letter) for letter in SYMBOLS]
        bits = st.slider("Table precision in bits", 2, 6, key="bits", on_change=change_bits)
        st.caption("Weights are normalized automatically. A zero weight still reserves one tick.")
    if not sum(weights):
        st.warning("Increase at least one weight to define a probability distribution.")
        return
    p = [v / sum(weights) for v in weights]
    total = 1 << bits
    end = total - 3
    with right:
        step = st.slider("Extra ticks assigned", 0, end, key="step")
        f, gains, winner = allocate(p, total, step)
        st.markdown(f"**{sum(f)} of {total} ticks allocated**")
        # The only HTML values interpolated here are fixed symbols, colors and integer counts.
        tiles = "".join(
            f'<div style="text-align:center;background:{bg};color:{label};'
            f'padding:10px 0;border-radius:4px;font-weight:600">{symbol}</div>'
            for symbol, n in zip(SYMBOLS + "·", f + [end-step])
            for bg, label in [TICK_COLORS[symbol]]
            for _ in range(n)
        )
        st.html(f'<div style="display:grid;grid-template-columns:repeat({min(total,16)},1fr);gap:4px">{tiles}</div>')
        st.dataframe(pd.DataFrame({"Symbol":list(SYMBOLS), "Probability":[f"{x:.2%}" for x in p],
                                   "Ticks":f, "Next saving (bits)":[f"{v:.6f}" for v in gains]}),
                     hide_index=True)
        if step < end:
            st.info(f"**{SYMBOLS[winner]} wins the next tick** with a saving of {gains[winner]:.6f} bits per symbol."
                    + (" Equal gains favor the first symbol." if gains.count(gains[winner]) > 1 else ""))
        else:
            st.success(f"Allocation complete. Expected overhead is {overhead_bits(p, f, total):.6f} bits per symbol.")
        for col, label, target in zip(st.columns(4), ["Start", "Back", "Next tick", "Finish"], [0, step-1, step+1, end]):
            col.button(label, on_click=move, args=(target,), disabled=target == step or not 0 <= target <= end,
                       type="primary" if label == "Next tick" else "secondary", width="stretch")
    st.markdown("#### Completed tables")
    st.caption("All four Python quantizers run to completion here. Lower KL means fewer wasted bits.")
    rows = []
    for key, fn in QUANTIZERS.items():
        table = fn(p, total)
        rows.append({"Method":METHODS[key], **dict(zip(SYMBOLS,table)), "KL (bits/symbol)":overhead_bits(p, table, total)})
    st.dataframe(rows, hide_index=True, column_config={"KL (bits/symbol)":st.column_config.ProgressColumn(
        format="%.6f", min_value=0., max_value=max(.000001, max(row["KL (bits/symbol)"] for row in rows)))})
    with st.expander("Why greedy works · Check every possible table"):
        st.latex(r"\Delta_i(j)=p_i\log_2(1+1/j)")
        st.write("As a symbol gains ticks, its next saving shrinks. Each symbol's best remaining saving is at the front of its list. Greedy therefore takes the largest remaining saving at every step.")
        best = overhead_bits(p, brute_force_quantizer(p,total),total)
        st.write(f"Exhaustive search checked {math.comb(total-1,2):,} tables. The minimum KL is {best:.6f} bits per symbol.")


def round_trip(text, bits, method):
    # Same fixed training sentence as the small roundtrip.py example.
    training = "یہ اردو کا ایک جملہ ہے۔".encode()
    counts = np.bincount(np.frombuffer(training, dtype=np.uint8), minlength=256)
    p = smooth(counts, np.full(256, 1/256)).tolist()
    f = QUANTIZERS[method](p, 1 << bits)
    source = text.encode()
    payload, used = encode(source, f)
    restored = bytes(decode(payload, f, len(source)))
    return source, payload, used, restored


def coder():
    st.subheader("Can we recover every byte?")
    st.caption("LIVE CALCULATION   /   A 48-bit arithmetic coder with a shared, fixed model of 256 byte values.")
    text = st.text_area("Message · Urdu, English or both", "اردو زبان خوبصورت ہے۔", max_chars=1500)
    a, b = st.columns(2)
    bits = a.slider("Frequency table precision", 8, 18, 14)
    method = b.selectbox("Quantizer", list(METHODS), index=3, format_func=METHODS.get)
    if not text:
        st.info("Enter a message to run the encoder.")
        return
    source, data, used, output = round_trip(text, bits, method)
    metrics([("Input", f"{len(source):,} bytes"), ("Payload", f"{len(data):,} bytes"),
             ("Meaningful bits", f"{used:,}"), ("Padding", f"{8*len(data)-used} bits")])
    if output != source:
        st.error("The recovered bytes differ.")
        return
    st.success("Exact match · Every original UTF-8 byte was recovered.")
    st.markdown("#### Decoded message")
    st.text(output.decode())
    st.caption(f"Payload size is {len(data)/len(source):.1%} of the input. The frequency table and byte count are shared. Short or unfamiliar messages can grow.")
    with st.expander("Inspect the encoded stream"):
        st.code(data.hex(" "), language=None)
        st.caption("Bytes in hexadecimal order. The final byte may contain padding.")
        st.write("Training sentence for this small model")
        st.text("یہ اردو کا ایک جملہ ہے۔")
    st.info("Full-file experiment · A separate 50,000-token BPE model recovered 20,192,403 bytes from a 3,803,640-byte payload.")


def results():
    st.subheader("Explore the measurements")
    tier = st.selectbox("Experiment", ["0 · Synthetic", "1 · Urdu characters", "2 · Urdu BPE", "3 · Qwen"], index=3)
    i = int(tier[0])
    name = "tier0_runtime_crossover" if i == 0 else f"tier{i}_summary"
    path = RESULTS / f"tier{i}/analysis/tables/{name}.csv"
    if not path.exists():
        st.warning("This table is missing. Use the results folder from the submission ZIP.")
        return
    df = pd.read_csv(path)
    st.caption("SAVED EXPERIMENT   /   These measurements come from the project's CSV files.")
    if i == 0:
        row = df.iloc[st.select_slider("Alphabet size", list(range(len(df))), value=2,
                                        format_func=lambda j: str(df.sigma.iloc[j]))]
        metrics([("Alphabet", f"{int(row.sigma):,}"), ("Crossover M", f"{int(row.iloc[1]):,}"),
                 ("Speedup at M = 262,144", f"{row.iloc[3]:.2f}×")])
        st.write("Crossover is the first tested table size from which threshold stayed faster in median runtime on the shared grid.")
        st.image(str(path.parents[1] / "figures/fig_runtime.png"))
        return
    if i < 3:
        options = {1:"One character",2:"Two characters"} if i == 1 else {0:"Unigram",1:"100 common bigrams"}
        order = st.radio("History", list(options), format_func=options.get, horizontal=True, index=1)
        df = df[df.order == order].copy()
        df["bits"] = np.log2(df["M"]).astype(int)
        cost = "overhead_bits"
        st.caption(f"Coverage · {df.coverage.iloc[0]:.2%} of test positions. Averages are weighted by context frequency.")
    else:
        cost = "mean_kl"
        st.caption("Qwen2.5-0.5B Base Q8 · 32 Urdu contexts · 151,936 probabilities per context. Each context has equal weight.")
    grid = df.pivot(index="bits",columns="quantizer",values=cost).rename(columns=METHODS)
    k = st.select_slider("Table precision in bits", grid.index.tolist(), key=f"precision{i}")
    selected = grid.loc[k].dropna()
    unit = "character" if i == 1 else "token"
    metrics([("Table slots", f"{1<<k:,}"), ("Threshold KL", f"{selected.Threshold:.5f}"),
             ("Lower KL vs naive", f"{1-selected.Threshold/selected.Naive:.1%}" if selected.Naive else "Both exact")])
    st.bar_chart(selected.rename("Expected overhead"), horizontal=True, color=ACCENT,
                 x_label=f"Extra bits per {unit}", height=235)
    st.caption("Lower is better. Greedy was skipped above its experiment's precision cap.")
    with st.expander("All measured precisions"):
        st.dataframe(grid.rename_axis("Bits").reset_index(), hide_index=True)
        st.download_button("Download summary CSV", path.read_bytes(), file_name=path.name)
    if i == 3:
        file = RESULTS / "tier3/tier3_contexts/context_000.npz"
        if file.exists():
            st.markdown("#### Recompute one Qwen prediction")
            st.caption("Runs the Python algorithms on the first saved vector. A single example can differ from the mean above.")
            if st.button(f"Run at {k} bits",type="primary"):
                with st.spinner("Quantizing 151,936 probabilities…"):
                    p, _ = load(file)
                    rows, values = run_group(p.tolist(), 1 << k, list(METHODS), 1, 18)
                for r in rows:
                    if r["error"]:
                        st.error(r["error"])
                st.table([{"Method":METHODS[n], "KL (bits/token)":f"{v:.6f}"} for n,v in values.items()])


def main():
    st.set_page_config(page_title="Urdu compression lab",page_icon="📊",layout="wide")
    st.caption("DESIGN AND ANALYSIS OF ALGORITHMS    /    URDU TEXT")
    st.title("Probability quantization lab")
    views = {"Allocate ticks":lab, "Compare experiments":results, "Encode & decode":coder}
    page = st.segmented_control("Choose a demonstration", list(views), default=next(iter(views)),
                                required=True, label_visibility="collapsed")
    views[page]()


if __name__ == "__main__":
    main()
