from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from demo import RESULTS, allocate, round_trip
from quantizers import greedy_quantizer

APP = Path(__file__).resolve().parents[1] / "demo.py"


def start(page):
    at = AppTest.from_file(str(APP), default_timeout=45).run()
    assert not at.exception
    at.segmented_control[0].set_value(page).run()
    assert not at.exception
    return at


@pytest.mark.parametrize("p", [[.75, .2, .05], [0., 1., 0.], [1/3]*3])
def test_tick_trace(p):
    for k in range(2, 7):
        m = 2**k
        assert allocate(p, m, m-3)[0] == greedy_quantizer(p, m)


def test_interactive_trace():
    at = start("Allocate ticks")
    assert at.slider(key="step").value == 4
    assert "B wins" in at.info[0].value
    at.button[2].click().run()
    assert "0.066794" in at.success[0].value
    at.slider(key="bits").set_value(2).run()
    assert not at.exception and at.slider(key="step").value == 0
    at.selectbox[0].select("Equal weights").run()
    assert "Equal gains" in at.info[0].value
    for s in "ABC":
        at.slider(key=s).set_value(0)
    at.run()
    assert at.warning and not at.exception


def test_coder_view():
    at = start("Encode & decode")
    text = "سلام!\nabc 123 🐪"
    at.text_area[0].set_value(text).run()
    assert not at.exception and at.text[0].value == text
    for name in ["greedy", "threshold", "largest_remainder", "naive"]:
        original, _, _, rebuilt = round_trip(text, 10, name)
        assert original == rebuilt == text.encode()
    at.text_area[0].set_value("").run()
    assert not at.exception and at.info


@pytest.mark.skipif(not (RESULTS/"tier3/analysis").exists(), reason="submission measurements absent")
def test_experiment_views():
    at = start("Compare experiments")
    assert at.metric[2].value == "34.8%"
    if at.button:
        at.button[0].click().run()
        assert not at.exception and at.table
    for name in ["0 · Synthetic","1 · Urdu characters","2 · Urdu BPE","3 · Qwen"]:
        at.selectbox[0].select(name).run()
        assert not at.exception and len(at.metric) == 3
        if at.radio:
            at.radio[0].set_value(at.radio[0].value - 1).run()
            assert not at.exception
