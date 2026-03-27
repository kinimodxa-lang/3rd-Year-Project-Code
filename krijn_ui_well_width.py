"""
krijn_ui.py — Streamlit dashboard for krijn_model.py

Run:
    pip install streamlit pandas matplotlib numpy
    python -m streamlit run krijn_ui.py

Place this file in the SAME folder as krijn_model.py.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import krijn_model as km

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Krijn Band-Structure Calculator",
    page_icon="⚛",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');
html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
.stApp { background-color: #0f1117; color: #e2e8f0; }
[data-testid="stSidebar"] { background-color: #161b27; border-right: 1px solid #2d3748; }
[data-testid="stMetric"] {
    background: #1a2035; border: 1px solid #2d3748;
    border-radius: 8px; padding: 14px 18px !important;
}
[data-testid="stMetric"] label {
    font-family: 'IBM Plex Mono', monospace; font-size: 0.68rem !important;
    letter-spacing: 0.08em; color: #64748b !important; text-transform: uppercase;
}
[data-testid="stMetric"] [data-testid="stMetricValue"] {
    font-family: 'IBM Plex Mono', monospace; font-size: 1.2rem !important; color: #7dd3fc !important;
}
.stButton > button {
    font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem;
    border-radius: 6px; border: 1px solid #2d3748;
    background: #1a2035; color: #94a3b8; padding: 5px 10px; transition: all 0.15s;
}
.stButton > button:hover { border-color: #7dd3fc; color: #7dd3fc; background: #1e2d45; }
h1, h2, h3 { font-family: 'IBM Plex Sans', sans-serif; font-weight: 600; color: #e2e8f0; }
hr { border-color: #2d3748 !important; }
[data-testid="stDataFrame"] { border: 1px solid #2d3748; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Matplotlib dark theme
# ─────────────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#1a2035", "axes.facecolor": "#1a2035",
    "axes.edgecolor": "#2d3748",   "axes.labelcolor": "#94a3b8",
    "axes.titlecolor": "#e2e8f0",  "xtick.color": "#64748b",
    "ytick.color": "#64748b",      "grid.color": "#2d3748",
    "grid.linewidth": 0.6,         "text.color": "#e2e8f0",
    "font.family": "monospace",    "legend.facecolor": "#1a2035",
    "legend.edgecolor": "#2d3748", "legend.fontsize": 8,
    "figure.dpi": 130,
})

ACCENT  = "#7dd3fc"
ACCENT2 = "#a78bfa"
ACCENT3 = "#34d399"
WARN    = "#fbbf24"
DANGER  = "#f87171"

# ─────────────────────────────────────────────────────────────────────────────
# Presets  —  (substrate binary, layer config)
# ─────────────────────────────────────────────────────────────────────────────
PRESETS = {
    "AlGaAs/GaAs":   dict(sub="GaAs", lkind="ternary_cm", lan="As", lc1="Al", lc2="Ga", lx=0.30),
    "InGaAs/InP":    dict(sub="InP",  lkind="ternary_cm", lan="As", lc1="In", lc2="Ga", lx=0.53),
    "InAs/GaSb":     dict(sub="GaSb", lkind="binary",     lbin="InAs"),
    "InGaSb/GaSb":   dict(sub="GaSb", lkind="ternary_cm", lan="Sb", lc1="In", lc2="Ga", lx=0.20),
    "AlGaSb/GaSb":   dict(sub="GaSb", lkind="ternary_cm", lan="Sb", lc1="Al", lc2="Ga", lx=0.30),
    "InAlAs/InP":    dict(sub="InP",  lkind="ternary_cm", lan="As", lc1="In", lc2="Al", lx=0.52),
    "GaAsSb/GaAs":   dict(sub="GaAs", lkind="ternary_am", lcat="Ga", la1="As", la2="Sb", lx=0.10),
    "InAs/InP":      dict(sub="InP",  lkind="binary",     lbin="InAs"),
    "InGaP/GaAs":    dict(sub="GaAs", lkind="ternary_cm", lan="P",  lc1="In", lc2="Ga", lx=0.49),
    "GaSb/AlGaSb":   dict(sub="AlSb", lkind="binary",     lbin="GaSb"),
}

_CATIONS = ["Al", "Ga", "In"]
_ANIONS  = ["P",  "As", "Sb"]


def _cats_for(anion):  return [c for c in _CATIONS if f"{c}{anion}"  in km.BINARY_DB]
def _ans_for(cation):  return [a for a in _ANIONS  if f"{cation}{a}" in km.BINARY_DB]


# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────
_DEFAULTS = dict(
    sub_kind="Binary", sub_bin="GaAs",
    sub_anion="As", sub_c1="Al", sub_c2="Ga", sub_x=0.0,
    sub_cat="Ga",   sub_a1="As", sub_a2="Sb", sub_xa=0.0,
    sub_c1q="Al", sub_c2q="Ga", sub_c3q="In", sub_xq=0.15, sub_yq=0.15,
    sub_c1_22="Al", sub_c2_22="In", sub_a1_22="As", sub_a2_22="Sb",
    sub_x22=0.5, sub_y22=0.5,

    lay_kind="Ternary (cation-mixed)", lay_bin="AlAs",
    lay_anion="As", lay_c1="Al", lay_c2="Ga", lay_x=0.30,
    lay_cat="Ga",   lay_a1="As", lay_a2="Sb", lay_xa=0.10,
    lay_c1q="Al", lay_c2q="Ga", lay_c3q="In", lay_xq=0.15, lay_yq=0.15,
    lay_c1_22="Al", lay_c2_22="In", lay_a1_22="As", lay_a2_22="Sb",
    lay_x22=0.5, lay_y22=0.5,

    orientation="001", relaxation=0.0, T_K=300,
    use_qw=True, well_nm=10.0,
)
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def _apply_preset(name: str):
    p = PRESETS[name]
    st.session_state.sub_kind = "Binary"
    st.session_state.sub_bin  = p["sub"]
    lkind = p["lkind"]
    if lkind == "binary":
        st.session_state.lay_kind = "Binary"
        st.session_state.lay_bin  = p["lbin"]
    elif lkind == "ternary_cm":
        st.session_state.lay_kind  = "Ternary (cation-mixed)"
        st.session_state.lay_anion = p["lan"]
        st.session_state.lay_c1    = p["lc1"]
        st.session_state.lay_c2    = p["lc2"]
        st.session_state.lay_x     = p["lx"]
    elif lkind == "ternary_am":
        st.session_state.lay_kind = "Ternary (anion-mixed)"
        st.session_state.lay_cat  = p["lcat"]
        st.session_state.lay_a1   = p["la1"]
        st.session_state.lay_a2   = p["la2"]
        st.session_state.lay_xa   = p["lx"]


# ─────────────────────────────────────────────────────────────────────────────
# Material builder widget
# ─────────────────────────────────────────────────────────────────────────────
def material_panel(prefix: str) -> km.IIIVAlloy:
    kind_opts = ["Binary", "Ternary (cation-mixed)", "Ternary (anion-mixed)",
                 "Quaternary 3-cation", "Quaternary 2×2"]
    kind = st.selectbox("Type", kind_opts, key=f"{prefix}_kind")

    if kind == "Binary":
        name = st.selectbox("Compound", sorted(km.BINARY_DB), key=f"{prefix}_bin")
        st.caption(f"Pure binary compound: **{name}**")
        return km.IIIVAlloy.binary(name)

    if kind == "Ternary (cation-mixed)":
        rc = st.columns(3)
        with rc[0]: anion = st.selectbox("Anion", _ANIONS,         key=f"{prefix}_anion")
        cats = _cats_for(anion)
        with rc[1]: ca = st.selectbox("Cation A", cats,            key=f"{prefix}_c1")
        with rc[2]: cb = st.selectbox("Cation B", [c for c in cats if c != ca], key=f"{prefix}_c2")
        x = st.slider(f"x  (fraction of {ca})", 0.0, 1.0,         key=f"{prefix}_x", step=0.001)
        st.caption(f"**{ca}**$_{{x={x:.3f}}}$ **{cb}**$_{{1-x={1-x:.3f}}}$ {anion}")
        return km.IIIVAlloy.ternary_cation_mixed(anion, ca, x, cb)

    if kind == "Ternary (anion-mixed)":
        rc = st.columns(3)
        with rc[0]: cat = st.selectbox("Cation", _CATIONS,         key=f"{prefix}_cat")
        ans = _ans_for(cat)
        with rc[1]: aa = st.selectbox("Anion X", ans,              key=f"{prefix}_a1")
        with rc[2]: ab = st.selectbox("Anion Y", [a for a in ans if a != aa], key=f"{prefix}_a2")
        x = st.slider(f"x  (fraction of {aa})", 0.0, 1.0,         key=f"{prefix}_xa", step=0.001)
        st.caption(f"{cat} **{aa}**$_{{x={x:.3f}}}$ **{ab}**$_{{1-x={1-x:.3f}}}$")
        return km.IIIVAlloy.ternary_anion_mixed(cat, aa, x, ab)

    if kind == "Quaternary 3-cation":
        rc = st.columns(4)
        with rc[0]: anion = st.selectbox("Anion", _ANIONS,         key=f"{prefix}_an_q")
        cats = _cats_for(anion)
        if len(cats) < 3: st.error("Need 3 cations for this anion."); st.stop()
        with rc[1]: ca = st.selectbox("Cation A", cats,            key=f"{prefix}_c1q")
        with rc[2]: cb = st.selectbox("Cation B", [c for c in cats if c != ca], key=f"{prefix}_c2q")
        with rc[3]: cc = st.selectbox("Cation C", [c for c in cats if c not in (ca,cb)], key=f"{prefix}_c3q")
        xc1, xc2 = st.columns(2)
        with xc1: x = st.slider(f"x ({ca})", 0.0, 1.0,            key=f"{prefix}_xq",  step=0.001)
        with xc2: y = st.slider(f"y ({cb})", 0.0, max(0.0,1.0-x), key=f"{prefix}_yq",  step=0.001)
        z = 1.0 - x - y
        if z < -1e-9: st.error("x + y > 1"); st.stop()
        st.caption(f"{ca}$_{{{x:.3f}}}$ {cb}$_{{{y:.3f}}}$ {cc}$_{{{z:.3f}}}$ {anion}")
        return km.IIIVAlloy.quaternary_case1_cation3(anion, ca, x, cb, y, cc)

    # Quaternary 2×2
    rc = st.columns(4)
    with rc[0]: ca = st.selectbox("Cation A", _CATIONS,            key=f"{prefix}_c1_22")
    with rc[1]: cb = st.selectbox("Cation B", [c for c in _CATIONS if c != ca], key=f"{prefix}_c2_22")
    with rc[2]: aa = st.selectbox("Anion X",  _ANIONS,             key=f"{prefix}_a1_22")
    with rc[3]: ab = st.selectbox("Anion Y",  [a for a in _ANIONS if a != aa], key=f"{prefix}_a2_22")
    xc1, xc2 = st.columns(2)
    with xc1: x = st.slider(f"x ({ca})", 0.0, 1.0,                key=f"{prefix}_x22", step=0.001)
    with xc2: y = st.slider(f"y ({aa})", 0.0, 1.0,                key=f"{prefix}_y22", step=0.001)
    needed  = [f"{ca}{aa}", f"{ca}{ab}", f"{cb}{aa}", f"{cb}{ab}"]
    missing = [b for b in needed if b not in km.BINARY_DB]
    if missing: st.error(f"Missing binaries: {missing}"); st.stop()
    st.caption(f"({ca}$_{{{x:.3f}}}${cb}$_{{{1-x:.3f}}}$)({aa}$_{{{y:.3f}}}${ab}$_{{{1-y:.3f}}}$)")
    return km.IIIVAlloy.quaternary_case2(ca, x, cb, aa, y, ab)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _eV(v):
    if v is None or (isinstance(v, float) and not math.isfinite(v)): return "—"
    return f"{v:.4f} eV"
def _nm(v):
    if v is None or (isinstance(v, float) and not math.isfinite(v)): return "—"
    return f"{v:.1f} nm"
def _pct(v): return f"{v:.4f}%"
def _GPa(v): return f"{v:.3f} GPa"


# ═════════════════════════════════════════════════════════════════════════════
# PAGE LAYOUT
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("# ⚛ Band-Structure & Heterostructure Calculator")
st.caption("Krijn (1991) model · III–V zincblende alloys · Al/Ga/In × P/As/Sb")
st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — MATERIAL SYSTEM
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("## 1 · Material system")

# ── Preset buttons ───────────────────────────────────────────────────────────
st.markdown("**Quick presets** — click any system to load it instantly:")
preset_cols = st.columns(len(PRESETS))
for col, name in zip(preset_cols, PRESETS):
    with col:
        if st.button(name, key=f"preset_{name}", use_container_width=True):
            _apply_preset(name)
            st.rerun()

st.markdown("")

# ── Substrate / Layer side by side ───────────────────────────────────────────
mat_left, mat_sep, mat_right = st.columns([1, 0.04, 1])

with mat_left:
    st.markdown("### 🔷 Substrate")
    st.caption("Thick relaxed buffer — sets the in-plane lattice constant.")
    substrate = material_panel("sub")

with mat_sep:
    st.markdown("<div style='width:1px;background:#2d3748;height:300px;margin:auto'></div>",
                unsafe_allow_html=True)

with mat_right:
    st.markdown("### 🔶 Epitaxial layer")
    st.caption("Thin layer grown on the substrate — may be pseudomorphically strained.")
    layer = material_panel("lay")

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — GROWTH PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("## 2 · Growth parameters")
gp1, gp2, gp3, gp4, gp5 = st.columns(5)
with gp1: orientation = st.selectbox("Orientation", ["001", "111"], key="orientation")
with gp2: relaxation  = st.slider("Relaxation", 0.0, 1.0, step=0.01, key="relaxation",
                                   help="0 = pseudomorphic, 1 = fully relaxed")
with gp3: T_K         = st.slider("Temperature (K)", 10, 600, step=5, key="T_K")
with gp4: use_qw      = st.toggle("Quantum well", key="use_qw")
with gp5: well_nm     = st.slider("Well width (nm)", 1.0, 50.0, step=0.5,
                                   key="well_nm", disabled=not use_qw)
st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# SIMULATION
# ─────────────────────────────────────────────────────────────────────────────
try:
    res = km.simulate_heterostructure(
        layer, substrate,
        orientation   = orientation,
        relaxation    = relaxation,
        well_width_nm = well_nm if use_qw else None,
        T_K           = float(T_K),
    )
    sim_ok = True
except Exception as exc:
    sim_ok  = False
    sim_err = exc

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — RESULTS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("## 3 · Results")

if not sim_ok:
    st.error(f"Simulation error: {sim_err}")
    st.stop()

lk = res.layer_bulk;     lb = res.layer_band
sk = res.substrate_bulk; sb = res.substrate_band
q  = res.quantum;        tr = res.transition;  cr = res.critical

m1,m2,m3,m4,m5,m6,m7 = st.columns(7)
m1.metric("Layer Eg (Γ)",        _eV(lk["Eg"]))
m2.metric("Layer Eg (strained)", _eV(lb["Eg_strained"]))
m3.metric("Fund. gap",           f"{_eV(lk['Eg_fund'])} ({lk['fund_valley']})")
m4.metric("ΔEv",                 _eV(res.offsets["dEv"]))
m5.metric("ΔEc",                 _eV(res.offsets["dEc"]))
m6.metric("Transition / λ",      f"{_eV(tr['E_transition_eV'])}  {_nm(tr['wavelength_nm'])}")
m7.metric("Critical thickness",  f"{cr['hc_nm']:.1f} nm" if math.isfinite(cr["hc_nm"]) else "∞")

if not lk["direct"]:
    st.warning(f"⚠️  **Indirect gap** — lowest valley is **{lk['fund_valley']}** "
               f"({_eV(lk['Eg_fund'])}).  Γ gap = {_eV(lk['Eg'])}.")
if use_qw and cr["exceeds_hc"]:
    st.error(f"🚨  Well width ({well_nm:.1f} nm) exceeds Matthews-Blakeslee critical thickness "
             f"({cr['hc_nm']:.1f} nm). Misfit dislocations expected.")
if use_qw and not res.wavefunctions["electron"].get("confined", False) and q["Ue_eV"] > 0:
    st.warning("⚠️  No electron bound state found — well may be too narrow or barrier too low.")

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab_band, tab_wf, tab_sweep, tab_data = st.tabs([
    "📊  Band diagram", "🌊  Wavefunctions", "📈  Composition sweep", "🗂  Full data",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Band diagram
# ══════════════════════════════════════════════════════════════════════════════
with tab_band:
    col_fig, col_info = st.columns([1.6, 1])

    with col_fig:
        fig, ax = plt.subplots(figsize=(6, 5))
        x_sub, x_lay, x_mid = [0.0, 0.4], [0.6, 1.0], 0.5

        def _draw_band(ax, xr, Ec, Ev, color, label):
            ax.hlines(Ec, *xr, color=color, lw=2.0)
            ax.hlines(Ev, *xr, color=color, lw=2.0, linestyle="--")
            mid = (xr[0]+xr[1])/2
            ax.text(mid, Ec+0.015, f"Ec={Ec:.3f}", ha="center", va="bottom",
                    fontsize=7, color=color, fontfamily="monospace")
            ax.text(mid, Ev-0.015, f"Ev={Ev:.3f}", ha="center", va="top",
                    fontsize=7, color=color, fontfamily="monospace")
            ax.text(mid, (Ec+Ev)/2, label, ha="center", va="center",
                    fontsize=9, color=color, alpha=0.4, fontweight="bold")

        _draw_band(ax, x_sub, sb["Ec"], sb["Ev"], ACCENT,  "substrate")
        _draw_band(ax, x_lay, lb["Ec"], lb["Ev"], ACCENT2, "layer")
        ax.axvline(x_mid, color="#4a5568", lw=1, linestyle=":")

        arr = dict(arrowstyle="<->", color=ACCENT3, lw=1.0)
        ax.annotate("", xy=(x_mid+0.02, lb["Ev"]), xytext=(x_mid+0.02, sb["Ev"]), arrowprops=arr)
        ax.text(x_mid+0.035, (lb["Ev"]+sb["Ev"])/2,
                f"ΔEv={res.offsets['dEv']:+.3f}", fontsize=7, color=ACCENT3,
                va="center", fontfamily="monospace")
        ax.annotate("", xy=(x_mid-0.02, lb["Ec"]), xytext=(x_mid-0.02, sb["Ec"]), arrowprops=arr)
        ax.text(x_mid-0.035, (lb["Ec"]+sb["Ec"])/2,
                f"ΔEc={res.offsets['dEc']:+.3f}", fontsize=7, color=ACCENT3,
                va="center", ha="right", fontfamily="monospace")

        if use_qw and q["Ee0_eV"] > 0:
            E_e = (lb["Ec"] if q["electron_in"]=="layer" else sb["Ec"]) + q["Ee0_eV"]
            ax.hlines(E_e, *x_lay, color=WARN, lw=1.5, linestyle="-.",
                      label=f"E₀(e⁻)={q['Ee0_eV']:.3f} eV")
            ax.text(x_lay[1]+0.01, E_e, f"E₀={q['Ee0_eV']:.3f}eV",
                    fontsize=6.5, color=WARN, va="center", fontfamily="monospace")

        if use_qw and q["Eh0_eV"] > 0:
            E_h = (lb["Ev"] if q["hole_in"]=="layer" else sb["Ev"]) - q["Eh0_eV"]
            ax.hlines(E_h, *x_lay, color=DANGER, lw=1.5, linestyle="-.",
                      label=f"E₀({q['hole_type']})={q['Eh0_eV']:.3f} eV")
            ax.text(x_lay[1]+0.01, E_h, f"E₀={q['Eh0_eV']:.3f}eV",
                    fontsize=6.5, color=DANGER, va="center", fontfamily="monospace")

        if use_qw and tr["E_transition_eV"] > 0:
            x_tr = (x_lay[0]+x_lay[1])/2
            ax.annotate("", xy=(x_tr, q["Ev_state_eV"]), xytext=(x_tr, q["Ec_state_eV"]),
                        arrowprops=dict(arrowstyle="->", color="#f472b6", lw=1.5))
            ax.text(x_tr+0.03, (q["Ec_state_eV"]+q["Ev_state_eV"])/2,
                    f"{tr['E_transition_eV']:.3f} eV\n{tr['wavelength_nm']:.0f} nm",
                    fontsize=7, color="#f472b6", va="center", fontfamily="monospace")

        ax.set_xlim(-0.05, 1.15)
        ax.set_ylabel("Energy (eV)", fontsize=9)
        ax.set_xticks([0.2, 0.8])
        ax.set_xticklabels(["Substrate", "Layer"], fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.set_title("Band alignment", fontsize=10, pad=8)
        if use_qw: ax.legend(loc="upper right", fontsize=7)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col_info:
        st.markdown("#### Offsets & strain")
        st.dataframe(pd.DataFrame([
            ("ΔEv",      _eV(res.offsets["dEv"])),
            ("ΔEc",      _eV(res.offsets["dEc"])),
            ("σxx",      _GPa(res.stress_GPa["sigma_xx"])),
            ("σzz",      _GPa(res.stress_GPa["sigma_zz"])),
            ("Mismatch", _pct(cr["mismatch_pct"])),
            ("ε∥",       f"{res.layer_strain['eps_parallel']:.5f}"),
            ("ε⊥",       f"{res.layer_strain['eps_perp']:.5f}"),
            ("hc (M-B)", f"{cr['hc_nm']:.1f} nm" if math.isfinite(cr["hc_nm"]) else "∞"),
        ], columns=["param","value"]), hide_index=True, use_container_width=True, height=298)

        st.markdown("#### Valley gaps — layer")
        vc = st.columns(3)
        vc[0].metric("Γ", _eV(lk["Eg"]))
        vc[1].metric("X", _eV(lk["Eg_X"]))
        vc[2].metric("L", _eV(lk["Eg_L"]))

        if use_qw:
            st.markdown("#### Confinement")
            st.dataframe(pd.DataFrame([
                ("Electron in",  q["electron_in"]),
                ("Hole in",      q["hole_in"]),
                ("Hole type",    q["hole_type"]),
                ("Ue (barrier)", _eV(q["Ue_eV"])),
                ("Uh (barrier)", _eV(q["Uh_eV"])),
                ("E₀ electron",  _eV(q["Ee0_eV"])),
                ("E₀ hole",      _eV(q["Eh0_eV"])),
                ("me",           f"{q['m_electron']:.4f} m₀"),
                ("mhole",        f"{q['m_hole']:.4f} m₀"),
            ], columns=["param","value"]), hide_index=True, use_container_width=True, height=330)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Wavefunctions
# ══════════════════════════════════════════════════════════════════════════════
with tab_wf:
    if not use_qw:
        st.info("Enable the quantum well in Section 2 to view wavefunctions.")
    else:
        e_wf = res.wavefunctions.get("electron", {})
        h_wf = res.wavefunctions.get("hole",     {})
        has_e = e_wf.get("confined", False)
        has_h = h_wf.get("confined", False)

        if not has_e and not has_h:
            st.warning("No bound states found. Try increasing well width or check band alignment.")
        else:
            ncols = 2 if (has_e and has_h) else 1
            fig2, axes = plt.subplots(1, ncols, figsize=(10 if ncols==2 else 5, 4))
            if ncols == 1: axes = [axes]

            def _plot_wf(ax, wf_dict, color, E0, L, carrier):
                z    = np.array(wf_dict["z_nm"])
                psi  = np.array(wf_dict["psi"])
                half = L / 2.0
                ax.axvspan(-half, half, color=color, alpha=0.07)
                ax.axvline(-half, color="#4a5568", lw=0.8, linestyle=":")
                ax.axvline( half, color="#4a5568", lw=0.8, linestyle=":")
                psi_max = float(np.max(np.abs(psi))) or 1.0
                U_plot  = psi_max * 0.85
                z_pot   = np.array([-z.max(), -half-1e-6, -half, half, half+1e-6, z.max()])
                ax.plot(z_pot, [U_plot,U_plot,0,0,U_plot,U_plot],
                        color="#4a5568", lw=1.2, linestyle="--", label="V(z)")
                ax.plot(z, psi,    color=color, lw=1.8, label=f"ψ(z)  E₀={E0:.3f} eV")
                ax.fill_between(z, psi, alpha=0.15, color=color)
                ax.plot(z, psi**2, color=color, lw=1.0, alpha=0.5, linestyle="-.", label="|ψ|²")
                ax.set_xlabel("z (nm)", fontsize=9)
                ax.set_ylabel("Amplitude (arb.)", fontsize=9)
                ax.set_title(f"{carrier}\nE₀={E0:.4f} eV  •  penetration={wf_dict['penetration_nm']:.2f} nm",
                             fontsize=8.5)
                ax.legend(fontsize=7.5); ax.grid(alpha=0.2)

            if has_e: _plot_wf(axes[0], e_wf, ACCENT,  q["Ee0_eV"], well_nm, "Electron")
            if has_h: _plot_wf(axes[1 if has_e else 0], h_wf, ACCENT2,
                               q["Eh0_eV"], well_nm, f"Hole ({q['hole_type']})")

            fig2.suptitle(f"Ground-state wavefunctions — L = {well_nm:.1f} nm", fontsize=10)
            fig2.tight_layout()
            st.pyplot(fig2, use_container_width=True)
            plt.close(fig2)

            wc = st.columns(4)
            if has_e:
                wc[0].metric("e⁻ E₀",          _eV(e_wf["E0_eV"]))
                wc[1].metric("e⁻ penetration",  f"{e_wf['penetration_nm']:.2f} nm")
            if has_h:
                wc[2].metric("hole E₀",         _eV(h_wf["E0_eV"]))
                wc[3].metric("hole penetration", f"{h_wf['penetration_nm']:.2f} nm")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Composition sweep
# ══════════════════════════════════════════════════════════════════════════════
with tab_sweep:
    st.markdown("### Sweep tools")
    st.caption("Sweep either **composition x** or **well width L** using the current substrate, layer, and growth settings.")

    sub_bulk_info = km.bulk_parameters(substrate)
    lay_bulk_info = km.bulk_parameters(layer, orientation=orientation)
    st.info(
        f"📌  Substrate from Section 1 — a = {sub_bulk_info['a']:.3f} Å, Eg = {sub_bulk_info['Eg']:.3f} eV.  "
        f"Layer from Section 1 — a = {lay_bulk_info['a']:.3f} Å, Eg = {lay_bulk_info['Eg']:.3f} eV."
    )

    sweep_mode = st.radio(
        "Sweep mode",
        ["Composition x", "Well width L"],
        horizontal=True,
        key="sweep_mode",
    )

    if sweep_mode == "Composition x":
        st.caption("Sweep **x** in a ternary layer while keeping the substrate fixed.")

        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            sw_an = st.selectbox("Anion", _ANIONS, index=1, key="sw_an")
            sw_c1 = st.selectbox("Cation A", _CATIONS, index=0, key="sw_c1")
            sw_c2 = st.selectbox("Cation B", [c for c in _CATIONS if c != sw_c1], index=0, key="sw_c2")
            st.caption(f"Layer: **{sw_c1}**$_x$**{sw_c2}**$_{{1-x}}${sw_an}")
        with sc2:
            sw_x0 = st.slider("x start", 0.0, 1.0, 0.0, 0.01, key="sw_x0")
            sw_x1 = st.slider("x end",   0.0, 1.0, 1.0, 0.01, key="sw_x1")
            sw_n  = st.slider("Points",  10,  200,  80,  5,    key="sw_n")
        with sc3:
            sw_qw = st.toggle("Include QW", value=use_qw, key="sw_qw")
            sw_L  = st.slider("Well width (nm)", 1.0, 50.0, well_nm, 0.5,
                              key="sw_L", disabled=not sw_qw)
            sw_T  = st.slider("Temperature (K)", 10, 600, T_K, 5, key="sw_T")

        if st.button("▶  Run composition sweep", type="primary"):
            if sw_x1 <= sw_x0:
                st.error("x end must be > x start.")
            elif f"{sw_c1}{sw_an}" not in km.BINARY_DB or f"{sw_c2}{sw_an}" not in km.BINARY_DB:
                st.error(f"Missing binary: {sw_c1}{sw_an} or {sw_c2}{sw_an}")
            else:
                xs = list(np.linspace(sw_x0, sw_x1, sw_n))
                with st.spinner("Running sweep…"):
                    rows = km.composition_sweep(
                        substrate     = substrate,
                        layer_factory = lambda x: km.IIIVAlloy.ternary_cation_mixed(sw_an, sw_c1, x, sw_c2),
                        x_values      = xs,
                        orientation   = orientation,
                        relaxation    = relaxation,
                        well_width_nm = sw_L if sw_qw else None,
                        T_K           = float(sw_T),
                    )
                df_sw = pd.DataFrame([r for r in rows if "error" not in r])

                if df_sw.empty:
                    st.error("All sweep points failed.")
                else:
                    if sw_qw and "hc_nm" in df_sw.columns:
                        hc_finite = df_sw["hc_nm"].replace([np.inf], np.nan).dropna()
                        if len(hc_finite) > 0:
                            hc_min = float(hc_finite.min())
                            n_exceed = int((hc_finite < sw_L).sum())
                            pct_exceed = 100 * n_exceed / len(hc_finite)
                            if hc_min < sw_L:
                                st.error(
                                    f"🚨  **Critical thickness exceeded** across {pct_exceed:.0f}% of the sweep range.  "
                                    f"Minimum hc ≈ **{hc_min:.1f} nm** vs well width {sw_L:.1f} nm.  "
                                    f"Pseudomorphic growth is not achievable at these compositions with this well width."
                                )
                            elif hc_min < sw_L * 3:
                                st.warning(
                                    f"⚠️  hc approaches the well width at some compositions "
                                    f"(min hc ≈ {hc_min:.1f} nm). Consider reducing well width."
                                )

                    fig3, axs = plt.subplots(2, 3, figsize=(12, 7))
                    fig3.suptitle(f"{sw_c1}ₓ{sw_c2}₁₋ₓ{sw_an} on substrate  |  T = {sw_T} K", fontsize=10)

                    def _sp(ax, col, color, label, ls="-"):
                        if col in df_sw:
                            ax.plot(df_sw["x"], df_sw[col], color=color, lw=1.8, linestyle=ls, label=label)

                    ax = axs[0,0]
                    _sp(ax,"Eg_bulk",ACCENT,"Γ gap"); _sp(ax,"Eg_X",ACCENT2,"X gap","--")
                    _sp(ax,"Eg_L",ACCENT3,"L gap","-."); _sp(ax,"Eg_fund",WARN,"Fund.",":")
                    ax.set_ylabel("Eg (eV)"); ax.set_title("Band gaps"); ax.legend(fontsize=7); ax.grid(alpha=0.25)

                    ax = axs[0,1]
                    _sp(ax,"dEv",ACCENT,"ΔEv"); _sp(ax,"dEc",ACCENT2,"ΔEc","--")
                    ax.axhline(0,color="#4a5568",lw=0.7)
                    ax.set_ylabel("Band offset (eV)"); ax.set_title("Band offsets"); ax.legend(fontsize=7); ax.grid(alpha=0.25)

                    ax = axs[0,2]
                    hc_vals = df_sw["hc_nm"].replace([np.inf], np.nan)
                    ax.plot(df_sw["x"], hc_vals, color=WARN, lw=1.8, label="hc (M-B)")
                    if sw_qw:
                        ax.axhline(sw_L, color=DANGER, lw=1.2, linestyle="--", label=f"L={sw_L:.1f} nm")
                        ax.fill_between(df_sw["x"], 0, hc_vals.fillna(0),
                                        where=(hc_vals.fillna(0) < sw_L),
                                        color=DANGER, alpha=0.13, label="exceeds hc")
                    hc_finite = hc_vals.dropna()
                    if len(hc_finite) > 0:
                        hc_min = max(float(hc_finite.min()), 0.05)
                        hc_max = float(hc_finite.max())
                        use_log = (hc_max / hc_min > 20) or (hc_max < (sw_L * 2 if sw_qw else 5))
                        if use_log:
                            ax.set_yscale("log")
                            ax.set_ylabel("hc (nm) — log scale")
                        else:
                            ax.set_ylabel("hc (nm)")
                        ax.text(0.03, 0.06, f"min hc ≈ {hc_min:.1f} nm",
                                transform=ax.transAxes, fontsize=7,
                                color=WARN, fontfamily="monospace")
                    else:
                        ax.set_ylabel("hc (nm)")
                    ax.legend(fontsize=7)
                    ax.set_title("Critical thickness")
                    ax.grid(alpha=0.25, which="both")

                    ax = axs[1,0]
                    _sp(ax,"E_transition_eV","#f472b6","E_trans")
                    ax.set_ylabel("Transition energy (eV)"); ax.set_title("Optical transition"); ax.grid(alpha=0.25)

                    ax = axs[1,1]
                    ax.plot(df_sw["x"], df_sw["wavelength_nm"].replace([np.inf,-np.inf],np.nan),
                            color=ACCENT3, lw=1.8)
                    ax.set_ylabel("λ (nm)"); ax.set_title("Wavelength"); ax.grid(alpha=0.25)

                    ax = axs[1,2]
                    _sp(ax,"sigma_xx_GPa",ACCENT2,"σxx")
                    ax.axhline(0,color="#4a5568",lw=0.7)
                    ax.set_ylabel("σxx (GPa)"); ax.set_title("Biaxial stress"); ax.grid(alpha=0.25)

                    for ax in axs.flat: ax.set_xlabel("x")
                    fig3.tight_layout()
                    st.pyplot(fig3, use_container_width=True)
                    plt.close(fig3)

                    if "fund_valley" in df_sw.columns:
                        cross = df_sw.loc[df_sw["fund_valley"] != "G", "x"]
                        if not cross.empty:
                            st.info(f"Γ → indirect crossover near x ≈ **{cross.iloc[0]:.3f}**")

                    st.divider()
                    st.dataframe(df_sw.round(5), use_container_width=True, height=280)
                    st.download_button(
                        "⬇  Download composition CSV",
                        df_sw.to_csv(index=False).encode(),
                        file_name=f"sweep_{sw_c1}{sw_c2}{sw_an}.csv",
                        mime="text/csv",
                    )

    else:
        st.caption("Sweep **well width L** for the currently selected layer/substrate system.")

        wl1, wl2, wl3 = st.columns(3)
        with wl1:
            ww_L0 = st.slider("L start (nm)", 1.0, 50.0, 2.0, 0.5, key="ww_L0")
            ww_L1 = st.slider("L end (nm)",   1.0, 50.0, max(10.0, well_nm), 0.5, key="ww_L1")
            ww_n  = st.slider("Points", 10, 200, 60, 5, key="ww_n")
        with wl2:
            ww_T = st.slider("Temperature (K)", 10, 600, T_K, 5, key="ww_T")
            st.metric("Current layer Γ gap", _eV(lay_bulk_info["Eg"]))
            st.metric("Current mismatch", _pct(res.critical["mismatch_pct"]))
        with wl3:
            st.metric("Current hc", f"{res.critical['hc_nm']:.1f} nm" if math.isfinite(res.critical["hc_nm"]) else "∞")
            st.metric("Current ΔEc", _eV(res.offsets["dEc"]))
            st.metric("Current ΔEv", _eV(res.offsets["dEv"]))

        if st.button("▶  Run well-width sweep", type="primary"):
            if ww_L1 <= ww_L0:
                st.error("L end must be > L start.")
            else:
                Ls = list(np.linspace(ww_L0, ww_L1, ww_n))
                with st.spinner("Running sweep…"):
                    rows = km.well_width_sweep(
                        layer         = layer,
                        substrate     = substrate,
                        well_width_values_nm = Ls,
                        orientation   = orientation,
                        relaxation    = relaxation,
                        T_K           = float(ww_T),
                    )
                df_sw = pd.DataFrame([r for r in rows if "error" not in r])

                if df_sw.empty:
                    st.error("All sweep points failed.")
                else:
                    hc_vals = df_sw["hc_nm"].replace([np.inf], np.nan)
                    hc_finite = hc_vals.dropna()
                    if len(hc_finite) > 0:
                        hc_now = float(hc_finite.iloc[0])
                        n_exceed = int(df_sw["exceeds_hc"].sum()) if "exceeds_hc" in df_sw else 0
                        if n_exceed > 0:
                            first_bad = float(df_sw.loc[df_sw["exceeds_hc"], "L_nm"].iloc[0])
                            st.warning(
                                f"⚠️  Critical thickness is exceeded once L ≳ **{first_bad:.1f} nm** "
                                f"(hc ≈ {hc_now:.1f} nm for this fixed composition)."
                            )

                    fig4, axs = plt.subplots(2, 3, figsize=(12, 7))
                    fig4.suptitle(f"Well-width sweep  |  T = {ww_T} K", fontsize=10)

                    def _spL(ax, col, color, label, ls="-"):
                        if col in df_sw:
                            ax.plot(df_sw["L_nm"], df_sw[col], color=color, lw=1.8, linestyle=ls, label=label)

                    ax = axs[0,0]
                    _spL(ax, "Ee0_eV", ACCENT, "e⁻ E₀")
                    _spL(ax, "Eh0_eV", ACCENT2, "hole E₀", "--")
                    ax.set_ylabel("Confinement energy (eV)")
                    ax.set_title("Ground-state energies")
                    ax.legend(fontsize=7)
                    ax.grid(alpha=0.25)

                    ax = axs[0,1]
                    _spL(ax, "E_transition_eV", "#f472b6", "E_trans")
                    ax.set_ylabel("Transition energy (eV)")
                    ax.set_title("Optical transition")
                    ax.grid(alpha=0.25)

                    ax = axs[0,2]
                    ax.plot(df_sw["L_nm"], df_sw["wavelength_nm"].replace([np.inf, -np.inf], np.nan),
                            color=ACCENT3, lw=1.8)
                    ax.set_ylabel("λ (nm)")
                    ax.set_title("Wavelength")
                    ax.grid(alpha=0.25)

                    ax = axs[1,0]
                    _spL(ax, "electron_penetration_nm", WARN, "e⁻ penetration")
                    _spL(ax, "hole_penetration_nm", DANGER, "hole penetration", "--")
                    ax.set_ylabel("Penetration depth (nm)")
                    ax.set_title("Wavefunction penetration")
                    ax.legend(fontsize=7)
                    ax.grid(alpha=0.25)

                    ax = axs[1,1]
                    ax.plot(df_sw["L_nm"], df_sw["L_nm"], color=ACCENT2, lw=1.8, label="L")
                    if len(hc_finite) > 0:
                        hc_now = float(hc_finite.iloc[0])
                        ax.axhline(hc_now, color=WARN, lw=1.2, linestyle="--", label=f"hc={hc_now:.1f} nm")
                        ax.fill_between(df_sw["L_nm"], df_sw["L_nm"], hc_now,
                                        where=(df_sw["L_nm"] > hc_now),
                                        color=DANGER, alpha=0.13, label="exceeds hc")
                    ax.set_ylabel("Length (nm)")
                    ax.set_title("Well width vs critical thickness")
                    ax.legend(fontsize=7)
                    ax.grid(alpha=0.25)

                    ax = axs[1,2]
                    _spL(ax, "dEv", ACCENT, "ΔEv")
                    _spL(ax, "dEc", ACCENT2, "ΔEc", "--")
                    ax.axhline(0, color="#4a5568", lw=0.7)
                    ax.set_ylabel("Band offset (eV)")
                    ax.set_title("Offsets (constant for fixed composition)")
                    ax.legend(fontsize=7)
                    ax.grid(alpha=0.25)

                    for ax in axs.flat:
                        ax.set_xlabel("L (nm)")
                    fig4.tight_layout()
                    st.pyplot(fig4, use_container_width=True)
                    plt.close(fig4)

                    st.divider()
                    st.dataframe(df_sw.round(5), use_container_width=True, height=280)
                    st.download_button(
                        "⬇  Download well-width CSV",
                        df_sw.to_csv(index=False).encode(),
                        file_name="well_width_sweep.csv",
                        mime="text/csv",
                    )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Full data
# ══════════════════════════════════════════════════════════════════════════════
with tab_data:
    st.markdown("### Full simulation output")
    dt1, dt2, dt3 = st.columns(3)

    def _df(d): return pd.DataFrame(
        [(k, f"{v:.6f}" if isinstance(v, float) else str(v)) for k, v in d.items()],
        columns=["param", "value"])

    with dt1:
        st.markdown("**Layer — bulk**");     st.dataframe(_df(res.layer_bulk),     hide_index=True, use_container_width=True)
        st.markdown("**Substrate — bulk**"); st.dataframe(_df(res.substrate_bulk), hide_index=True, use_container_width=True)
    with dt2:
        st.markdown("**Layer — strain**");        st.dataframe(_df(res.layer_strain), hide_index=True, use_container_width=True)
        st.markdown("**Layer — band edges**");    st.dataframe(_df(res.layer_band),   hide_index=True, use_container_width=True)
        st.markdown("**Stress (GPa)**");          st.dataframe(_df(res.stress_GPa),   hide_index=True, use_container_width=True)
    with dt3:
        st.markdown("**Quantum / confinement**"); st.dataframe(_df(res.quantum),      hide_index=True, use_container_width=True)
        st.markdown("**Transition**");            st.dataframe(_df(res.transition),    hide_index=True, use_container_width=True)
        st.markdown("**Critical thickness**");    st.dataframe(_df(res.critical),      hide_index=True, use_container_width=True)

    st.divider()
    flat = {
        **{f"layer_bulk_{k}": v  for k,v in res.layer_bulk.items()},
        **{f"sub_bulk_{k}": v    for k,v in res.substrate_bulk.items()},
        **{f"strain_{k}": v      for k,v in res.layer_strain.items()},
        **{f"layer_band_{k}": v  for k,v in res.layer_band.items()},
        **{f"stress_{k}": v      for k,v in res.stress_GPa.items()},
        **{f"offsets_{k}": v     for k,v in res.offsets.items()},
        **{f"quantum_{k}": v     for k,v in res.quantum.items()},
        **{f"transition_{k}": v  for k,v in res.transition.items()},
        **{f"critical_{k}": v    for k,v in res.critical.items()},
    }
    st.download_button("⬇  Download full results as CSV",
                       pd.DataFrame([flat]).to_csv(index=False).encode(),
                       file_name="krijn_results.csv", mime="text/csv")
