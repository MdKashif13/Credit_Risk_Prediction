"""Smoke test for app.py using a stand-in `streamlit` module (for machines without Streamlit).

It cannot check how the page looks, only that every code path runs: load -> train -> all five tabs.
Run: python tests/smoke_app.py
"""
import runpy
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

config.RAW_DIR = Path(tempfile.mkdtemp())  # force the bundled sample

state, clicks = {}, {"train": True}
st = MagicMock()
st.session_state = state
st.cache_data = lambda *a, **k: (lambda f: f)


class Stop(Exception):
    pass


def stop():
    raise Stop()


def make_column():
    col = MagicMock()
    col.selectbox.side_effect = lambda label, options, index=0, **kw: options[index]
    col.number_input.side_effect = lambda label, **kw: kw["value"]
    return col


def columns(spec, **kw):
    return [make_column() for _ in range(spec if isinstance(spec, int) else len(spec))]


def button(label, **kw):
    if "Train" in label:
        value, clicks["train"] = clicks["train"], False
        return value
    return False


def keyed(default_getter):
    def fn(label, *args, **kw):
        return state[kw["key"]] if kw.get("key") in state else default_getter(label, *args, **kw)
    return fn


st.stop.side_effect = stop
st.columns.side_effect = columns
st.tabs.side_effect = lambda labels: [MagicMock() for _ in labels]
st.sidebar.radio.side_effect = lambda label, options, **kw: options[1]
st.sidebar.selectbox.side_effect = keyed(lambda label, options, index=0, **kw: options[index])
st.selectbox.side_effect = keyed(lambda label, options, index=0, **kw: options[index])
st.sidebar.slider.side_effect = keyed(lambda label, *a, **kw: kw.get("value", 1))
st.sidebar.number_input.side_effect = lambda label, **kw: kw["value"]
st.number_input.side_effect = lambda label, **kw: kw["value"]
st.sidebar.multiselect.side_effect = lambda label, options, default=None, **kw: list(default or [])
st.sidebar.button.side_effect = button
sys.modules["streamlit"] = st

for run in (1, 2):
    runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
    print(f"run {run} completed;", "results in session:", "results" in state)
rendered = st.pyplot.call_count
print("figures rendered:", rendered, "| metrics:", st.metric.call_count if False else "n/a")
assert "results" in state and rendered > 15
print("SMOKE TEST PASSED")
