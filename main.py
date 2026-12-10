import io
import math

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Machine Failure Check", page_icon="⚙️", layout="wide")

FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

PRESETS = {
    "Healthy run": dict(t="M", air=298.1, proc=308.6, rpm=1551, torque=42.8, wear=0),
    "Worn tool": dict(t="L", air=302.5, proc=312.8, rpm=1350, torque=45.0, wear=240),
    "Overstrain": dict(t="L", air=301.2, proc=311.5, rpm=1250, torque=65.0, wear=200),
    "Poor cooling": dict(t="M", air=302.0, proc=310.0, rpm=1300, torque=40.0, wear=100),
    "High power": dict(t="H", air=299.5, proc=309.8, rpm=2200, torque=60.0, wear=50),
}

DEFAULTS = dict(t="M", air=298.1, proc=308.6, rpm=1551, torque=42.8, wear=0)


@st.cache_resource
def load_model(path="machine_failure_model.pkl"):
    return joblib.load(path)


def apply_preset(name):
    for k, v in PRESETS[name].items():
        st.session_state[k] = v


for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### Quick scenarios")
    for name in PRESETS:
        st.button(name, on_click=apply_preset, args=(name,), use_container_width=True)
    st.button(
        "Reset",
        on_click=lambda: [st.session_state.__setitem__(k, v) for k, v in DEFAULTS.items()],
        use_container_width=True,
    )

# ------------------------------------------------------------------ theme
# Follow Streamlit's own theme (Settings menu) instead of a custom toggle.
def is_dark_theme():
    try:
        return st.context.theme.type == "dark"  # Streamlit >= 1.46
    except Exception:  # noqa: BLE001
        return st.get_option("theme.base") == "dark"


dark = is_dark_theme()
# Only status colours depend on the theme; panels use neutral translucent
# colours so they blend with whatever background Streamlit is using.
c = dict(
    ok="#3fb68b" if dark else "#1f8a65",
    bad="#ef5a4c" if dark else "#cc3a2d",
    panel="rgba(128,128,128,0.08)",
    line="rgba(128,128,128,0.30)",
    muted="rgba(128,128,128,0.95)",
)

st.markdown(
    f"""
<style>
.block-container {{ padding-top:2rem; max-width:1200px; }}
.panel {{
    background:{c['panel']}; border:1px solid {c['line']}; border-radius:8px;
    padding:1.1rem 1.3rem; margin-bottom:1rem;
}}
.verdict {{
    border-radius:8px; padding:1.4rem 1.5rem; border:1px solid {c['line']};
    border-left:8px solid var(--tone); background:{c['panel']};
}}
.verdict h2 {{ margin:0 0 .2rem 0; color:var(--tone) !important; font-size:1.9rem; }}
.verdict p {{ margin:0; color:{c['muted']}; }}
.stat {{ display:flex; justify-content:space-between; padding:.45rem 0;
    border-bottom:1px solid {c['line']}; }}
.stat:last-child {{ border-bottom:none; }}
.stat span:first-child {{ color:{c['muted']}; }}
.bar {{ height:10px; border-radius:5px; background:{c['line']}; overflow:hidden; margin:.4rem 0 .2rem; }}
.bar > div {{ height:100%; background:var(--tone); }}
.flag {{ padding:.35rem 0; font-size:.93rem; }}
</style>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ header
st.title("⚙️ Machine Failure Check")
st.caption("Set the machine's current readings and see whether the model expects a failure.")

try:
    model = load_model()
except Exception as e:  # noqa: BLE001
    st.error(
        "Could not load `machine_failure_model.pkl`. Put it in the same folder as this "
        f"app and restart.\n\nDetails: {e}"
    )
    st.stop()


def is_failure(pred):
    try:
        return int(pred) == 1
    except (ValueError, TypeError):
        return str(pred).strip().lower() in {"failure", "fail", "yes", "true"}


tab_single, tab_batch = st.tabs(["Single machine", "Batch (CSV)"])

# ------------------------------------------------------------------ single
with tab_single:
    left, right = st.columns([1.1, 1], gap="large")

    with left:
        st.markdown("#### Readings")
        mtype = st.segmented_control(
            "Quality type",
            ["L", "M", "H"],
            key="t",
            format_func={"L": "L · Low", "M": "M · Medium", "H": "H · High"}.get,
            selection_mode="single",
        ) or st.session_state["t"]

        c1, c2 = st.columns(2)
        air = c1.slider("Air temperature [K]", 290.0, 310.0, step=0.1, key="air")
        proc = c2.slider("Process temperature [K]", 300.0, 320.0, step=0.1, key="proc")
        rpm = c1.slider("Rotational speed [rpm]", 1000, 3000, step=10, key="rpm")
        torque = c2.slider("Torque [Nm]", 3.0, 80.0, step=0.1, key="torque")
        wear = st.slider("Tool wear [min]", 0, 260, step=1, key="wear")

        run = st.button("Check machine", type="primary", use_container_width=True)

    # derived values
    power = torque * rpm * 2 * math.pi / 60  # watts
    temp_diff = proc - air
    strain = wear * torque
    strain_limit = {"L": 11000, "M": 12000, "H": 13000}[mtype]

    with right:
        st.markdown("#### Result")
        slot = st.empty()

        row = pd.DataFrame(
            [[mtype, air, proc, rpm, torque, wear]], columns=FEATURES
        )
        # auto-update on every change, button just forces a refresh
        pred = model.predict(row)[0]
        failed = is_failure(pred)

        prob = None
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(row)[0]
                classes = list(getattr(model, "classes_", range(len(proba))))
                idx = next((i for i, k in enumerate(classes) if is_failure(k)), None)
                if idx is not None:
                    prob = float(proba[idx])
            except Exception:  # noqa: BLE001
                prob = None

        tone = c["bad"] if failed else c["ok"]
        title = "Failure likely" if failed else "Running normally"
        sub = (
            "The model expects this machine to fail under these conditions."
            if failed
            else "The model sees no failure under these conditions."
        )
        bar = ""
        if prob is not None:
            bar = (
                f'<div class="bar"><div style="width:{prob*100:.0f}%"></div></div>'
                f'<p>Failure probability: <b>{prob*100:.1f}%</b></p>'
            )
        slot.markdown(
            f'<div class="verdict" style="--tone:{tone}"><h2>{title}</h2>'
            f"<p>{sub}</p>{bar}</div>",
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
<div class="panel" style="margin-top:1rem">
<div class="stat"><span>Temperature gap</span><b>{temp_diff:.1f} K</b></div>
<div class="stat"><span>Mechanical power</span><b>{power:,.0f} W</b></div>
<div class="stat"><span>Wear × torque</span><b>{strain:,.0f} / {strain_limit:,}</b></div>
</div>
""",
            unsafe_allow_html=True,
        )

        flags = []
        if wear >= 200:
            flags.append("Tool wear is high. Consider replacing the tool.")
        if strain > strain_limit:
            flags.append(f"Wear × torque is above the usual limit for type {mtype}.")
        if power < 3500 or power > 9000:
            flags.append("Power is outside the typical 3,500–9,000 W range.")
        if temp_diff < 8.6 and rpm < 1380:
            flags.append("Small temperature gap at low speed suggests poor heat removal.")
        if flags:
            st.markdown("**Things to look at**")
            for f in flags:
                st.markdown(f'<div class="flag">⚠️ {f}</div>', unsafe_allow_html=True)
            st.caption("Hints use common rules of thumb for this dataset, not the model itself.")

# ------------------------------------------------------------------ batch
with tab_batch:
    st.markdown("#### Check many machines at once")
    st.caption("Upload a CSV with these columns: " + ", ".join(FEATURES))

    sample = pd.DataFrame(
        {
            "Type": ["M", "L", "H", "M", "L", "H", "M", "L", "H", "M"],
            "Air temperature [K]": [298.1, 298.2, 300.5, 301.2, 302.5, 299.5, 303.0, 297.5, 300.0, 301.0],
            "Process temperature [K]": [308.6, 308.7, 310.8, 311.5, 312.8, 309.8, 313.2, 307.9, 310.2, 311.0],
            "Rotational speed [rpm]": [1551, 1408, 1800, 1250, 1350, 2200, 1200, 1600, 1450, 2000],
            "Torque [Nm]": [42.8, 46.3, 25.5, 65.0, 70.0, 15.0, 72.0, 38.0, 50.0, 20.0],
            "Tool wear [min]": [0, 3, 35, 180, 220, 210, 240, 80, 250, 120],
        }
    )

    st.download_button(
        "Download sample CSV",
        sample.to_csv(index=False).encode(),
        "sample_machines.csv",
        "text/csv",
    )
    up = st.file_uploader("CSV file", type="csv")
    df = pd.read_csv(up) if up else None
    if df is None and st.toggle("Use sample data", value=False):
        df = sample

    if df is not None:
        missing = [f for f in FEATURES if f not in df.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            preds = model.predict(df[FEATURES])
            out = df.copy()
            out["Result"] = ["Failure likely" if is_failure(p) else "Normal" for p in preds]
            n_fail = int((out["Result"] == "Failure likely").sum())
            m1, m2, m3 = st.columns(3)
            m1.metric("Machines", len(out))
            m2.metric("Failure likely", n_fail)
            m3.metric("Normal", len(out) - n_fail)
            st.dataframe(
                out.style.map(
                    lambda v: f"color:{c['bad']};font-weight:600" if v == "Failure likely" else "",
                    subset=["Result"],
                ),
                use_container_width=True,
            )
            st.download_button(
                "Download results",
                out.to_csv(index=False).encode(),
                "predictions.csv",
                "text/csv",
            )