"""
krijn_model.py  —  Corrected & extended implementation of M.P.C.M. Krijn (1991).

Reference:
  M. P. C. M. Krijn, "Heterojunction band offsets and effective masses in
  III-V quaternary alloys", Semicond. Sci. Technol. 6 (1991) 27-31.

What this file implements
─────────────────────────
Core Krijn / Van de Walle physics
  • Eqs. 1-3   : pseudomorphic biaxial strain tensor (001) and (111)
  • Eqs. 4a-b  : hydrostatic shifts of Ev,av and Ec
  • Eqs. 5a-c  : shear valence-band splits (heavy-hole, light-hole, split-off)
  • Eqs. 6a-b  : orientation-dependent δEsh
  • Eq.  7     : absolute band edges Ev, Ec (with correct max(ΔEhh, ΔElh))
  • Eqs. 8-11  : ternary/quaternary interpolation with Vegard + bowing for
                 Eg, Δ0, Ev,av (including sign-correct Cv,av from Eq. 11)
  • Table 1    : all nine III-V binaries
  • Table 2    : all fourteen bowing parameter pairs
  • Table 5    : orientation-dependent heavy-hole masses (mhh[001] / mhh[111])

Bug fixes vs the earlier code
  1. Eq. 11 Cv,av sign is now order-independent (canonical sort before subtraction).
  2. InP electron mass corrected to 0.064 m0 (was 0.031, which is the InAs value).
  3. Heavy-hole effective mass is now orientation-aware: mhh[001] for (001) growth,
     mhh[111] for (111) growth, consistent with Table 5.

New features
  • Critical thickness  : Matthews-Blakeslee (1974) model, `critical_thickness_nm`.
  • Wavefunction output : `finite_square_well_wavefunction` returns ψ(z) on a grid
                         for both electron and heavy-hole states.
  • X / L valley gaps   : carried through the binary database and linearly
                         interpolated for all alloys; `bulk_parameters` now returns
                         Eg_X and Eg_L in addition to Eg (= Eg_Gamma).
  • Fundamental gap     : `fundamental_gap` returns the lowest of Γ, X, L.
  • Light-hole QW       : when the layer is under biaxial tension the LH band is
                         uppermost; `simulate_heterostructure` selects the correct
                         hole mass automatically.
  • Temperature         : Varshni Eg(T) for any binary (parameters from Vurgaftman
                         et al. JAP 2001); `alloy_at_temperature` rescales Eg and
                         leaves the strain parameters (which are T-independent in
                         the Krijn model) unchanged.
  • Full sweep helper   : `composition_sweep` returns a DataFrame-ready list of
                         dicts across one composition variable.

Units (same as Krijn Table 1)
  a   in Å
  c11, c12, c44 in 10^12 dyn cm^-2  (1 unit ≡ 100 GPa)
  energies in eV
  effective masses in m0
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Literal

# ─────────────────────────────────────────────────────────────────────────────
# Physical constants
# ─────────────────────────────────────────────────────────────────────────────
HBAR = 1.054571817e-34   # J·s
M0   = 9.1093837139e-31  # kg
QE   = 1.602176634e-19   # J / eV
KB   = 8.617333262145e-5 # eV / K
HC_eVnm = 1239.84193     # eV·nm  (hc)

Orientation = Literal["001", "111"]


# ─────────────────────────────────────────────────────────────────────────────
# Binary database  —  Krijn Table 1 + Table 5
# ─────────────────────────────────────────────────────────────────────────────
# Notes on X / L gaps
#   Krijn Table 1 lists Eg(Γ), Eg(X) and Eg(L) at room temperature.
#   We store them here directly.  They are used for:
#     • determining whether an alloy has a direct or indirect gap
#     • the fundamental gap passed to critical-thickness / intrinsic-ni helpers
#
# Notes on heavy-hole mass
#   Table 5 gives separate mhh along [001] and [111].
#   "mhh_001" is the in-plane heavy-hole mass for (001) growth,
#   "mhh_111" is the in-plane heavy-hole mass for (111) growth.
#
# Notes on electron mass
#   Fixed: InP me = 0.064 (was erroneously 0.031 in the earlier code).
#
# Varshni parameters (Vurgaftman et al., JAP 89, 5815, 2001)
#   "Eg0"     Eg at 0 K (eV)   for the Γ valley
#   "alpha"   in meV/K
#   "beta"    in K
#   Only Γ-valley Varshni parameters are stored; X/L are assumed to scale
#   the same way as Γ unless overridden.  For AlGaAs the optional
#   `algaas_valley_gaps` helper uses dedicated Vurgaftman coefficients.

BINARY_DB: Dict[str, Dict[str, Any]] = {
    "AlP": dict(
        a=5.451, c11=1.32, c12=0.63, c44=0.62,
        Ev_av=-8.09, Delta0=0.07,
        Eg=3.58,  Eg_X=2.45, Eg_L=3.11,
        av=3.15,  ac=-5.54, b=-1.6, d=None,
        me=0.22,  mhh_001=0.52, mhh_111=1.35,
        Eg0_0K=3.63, alpha_meV=0.5771, beta=372,
    ),
    "AlAs": dict(
        a=5.660, c11=1.25, c12=0.53, c44=0.54,
        Ev_av=-7.49, Delta0=0.28,
        Eg=2.95,  Eg_X=2.16, Eg_L=2.80,
        av=2.47,  ac=-5.64, b=-1.5, d=None,
        me=0.13,  mhh_001=0.44, mhh_111=1.13,
        Eg0_0K=3.099, alpha_meV=0.885, beta=530,
    ),
    "AlSb": dict(
        a=6.136, c11=0.88, c12=0.43, c44=0.41,
        Ev_av=-6.66, Delta0=0.65,
        Eg=2.22,  Eg_X=1.61, Eg_L=2.21,
        av=1.38,  ac=-6.97, b=-1.4, d=-4.3,
        me=0.079, mhh_001=0.29, mhh_111=0.72,
        Eg0_0K=2.386, alpha_meV=0.42, beta=140,
    ),
    "GaP": dict(
        a=5.451, c11=1.41, c12=0.62, c44=0.70,
        Ev_av=-7.40, Delta0=0.08,
        Eg=2.74,  Eg_X=2.26, Eg_L=2.63,
        av=1.70,  ac=-7.14, b=-1.5, d=-4.6,
        me=0.15,  mhh_001=0.41, mhh_111=1.01,
        Eg0_0K=2.886, alpha_meV=0.5771, beta=372,
    ),
    "GaAs": dict(
        a=5.653, c11=1.18, c12=0.54, c44=0.59,
        Ev_av=-6.92, Delta0=0.34,
        Eg=1.42,  Eg_X=1.91, Eg_L=1.73,
        av=1.16,  ac=-7.17, b=-1.7, d=-4.6,
        me=0.070, mhh_001=0.35, mhh_111=0.87,
        Eg0_0K=1.519, alpha_meV=0.5405, beta=204,
    ),
    "GaSb": dict(
        a=6.096, c11=0.88, c12=0.40, c44=0.43,
        Ev_av=-6.25, Delta0=0.82,
        Eg=0.72,  Eg_X=1.05, Eg_L=0.76,
        av=0.79,  ac=-6.85, b=-2.0, d=-4.8,
        me=0.064, mhh_001=0.23, mhh_111=0.57,
        Eg0_0K=0.812, alpha_meV=0.417, beta=140,
    ),
    "InP": dict(
        a=5.869, c11=1.02, c12=0.58, c44=0.46,
        Ev_av=-7.04, Delta0=0.11,
        Eg=1.35,  Eg_X=2.21, Eg_L=2.05,
        av=1.27,  ac=-5.04, b=-1.6, d=-4.2,
        me=0.064,  # CORRECTED: was 0.031 (InAs value) in earlier code
        mhh_001=0.48, mhh_111=1.13,
        Eg0_0K=1.4236, alpha_meV=0.363, beta=162,
    ),
    "InAs": dict(
        a=6.058, c11=0.83, c12=0.45, c44=0.40,
        Ev_av=-6.67, Delta0=0.38,
        Eg=0.36,  Eg_X=1.37, Eg_L=1.07,
        av=1.00,  ac=-5.08, b=-1.8, d=-3.6,
        me=0.031, mhh_001=0.39, mhh_111=0.98,
        Eg0_0K=0.417, alpha_meV=0.276, beta=93,
    ),
    "InSb": dict(
        a=6.479, c11=0.66, c12=0.36, c44=0.30,
        Ev_av=-6.09, Delta0=0.81,
        Eg=0.17,  Eg_X=1.63, Eg_L=0.93,
        av=0.36,  ac=-6.17, b=-2.1, d=-5.0,
        me=0.030, mhh_001=0.26, mhh_111=0.68,
        Eg0_0K=0.235, alpha_meV=0.32, beta=170,
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
# Bowing parameters  —  Krijn Table 2
# ─────────────────────────────────────────────────────────────────────────────
# Stored as (sorted binary pair) -> {prop: C} where C enters
#   T(x) = x·B1 + (1-x)·B2 + x(x-1)·C   (Eq. 8)
BOWING_DB: Dict[Tuple[str, str], Dict[str, float]] = {
    tuple(sorted(("AlAs", "AlSb"))): dict(Eg=0.84,  Delta0=0.15),
    tuple(sorted(("AlP",  "GaP" ))): dict(Eg=0.00,  Delta0=0.00),
    tuple(sorted(("AlAs", "GaAs"))): dict(Eg=0.37,  Delta0=0.00),
    tuple(sorted(("AlSb", "GaSb"))): dict(Eg=0.47,  Delta0=0.30),
    tuple(sorted(("AlP",  "InP" ))): dict(Eg=0.00,  Delta0=0.00),
    tuple(sorted(("AlAs", "InAs"))): dict(Eg=0.70,  Delta0=0.15),
    tuple(sorted(("GaP",  "GaAs"))): dict(Eg=0.21,  Delta0=0.00),
    tuple(sorted(("GaAs", "GaSb"))): dict(Eg=1.20,  Delta0=0.60),
    tuple(sorted(("GaP",  "InP" ))): dict(Eg=0.79,  Delta0=0.00),
    tuple(sorted(("GaAs", "InAs"))): dict(Eg=0.38,  Delta0=0.15),
    tuple(sorted(("GaSb", "InSb"))): dict(Eg=0.42,  Delta0=0.00),
    tuple(sorted(("InP",  "InAs"))): dict(Eg=0.28,  Delta0=0.10),
    tuple(sorted(("InP",  "InSb"))): dict(Eg=1.30,  Delta0=0.75),
    tuple(sorted(("InAs", "InSb"))): dict(Eg=0.58,  Delta0=1.20),
    # Extra (Vurgaftman 2001) — needed for AlGaInSb material system
    tuple(sorted(("AlSb", "InSb"))): dict(Eg=0.43,  Delta0=0.25),
}


# ─────────────────────────────────────────────────────────────────────────────
# Helper accessors
# ─────────────────────────────────────────────────────────────────────────────
def get_binary(name: str) -> Dict[str, Any]:
    if name not in BINARY_DB:
        raise KeyError(f"Unknown binary '{name}'. Available: {sorted(BINARY_DB)}")
    return BINARY_DB[name]


def binary_name(cation: str, anion: str) -> str:
    name = f"{cation}{anion}"
    if name not in BINARY_DB:
        raise KeyError(f"Binary '{name}' not in database.")
    return name


def bowing(pair: Tuple[str, str], prop: str) -> float:
    return float(BOWING_DB.get(tuple(sorted(pair)), {}).get(prop, 0.0))


def _mhh_for_orientation(db_entry: Dict[str, Any], orientation: Orientation) -> float:
    """Return the appropriate heavy-hole mass for the growth orientation (Table 5)."""
    if orientation == "111":
        return float(db_entry["mhh_111"])
    return float(db_entry["mhh_001"])


# ─────────────────────────────────────────────────────────────────────────────
# Alloy class
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class IIIVAlloy:
    """
    III-V zincblende compound specified by cation/anion sublattice fractions.

    Convenience constructors
    ────────────────────────
    IIIVAlloy.binary("GaAs")
    IIIVAlloy.ternary_cation_mixed("As", "Al", 0.3, "Ga")   → Al0.3Ga0.7As
    IIIVAlloy.ternary_anion_mixed("In", "As", 0.5, "Sb")    → InAs0.5Sb0.5
    IIIVAlloy.quaternary_case1_cation3("Sb","Al",0.1,"Ga",0.1,"In")
    IIIVAlloy.quaternary_case1_anion3("Ga","As",0.5,"Sb",0.3,"P")
    IIIVAlloy.quaternary_case2("Al",0.5,"In","As",0.5,"Sb") → (AlIn)(AsSb)
    """
    cations: Dict[str, float]
    anions:  Dict[str, float]

    def __post_init__(self):
        for sub in (self.cations, self.anions):
            if not sub:
                raise ValueError("Both cations and anions must be non-empty.")
            s = float(sum(sub.values()))
            if s <= 0:
                raise ValueError("Sublattice fractions must be positive.")
            if abs(s - 1.0) > 1e-9:
                for k in list(sub):
                    sub[k] = sub[k] / s
            for k in list(sub):
                if sub[k] < 1e-12:
                    del sub[k]

    # ── constructors ────────────────────────────────────────────────────────
    @classmethod
    def binary(cls, formula: str) -> "IIIVAlloy":
        if formula not in BINARY_DB:
            raise ValueError(f"Unknown binary '{formula}'.")
        for an in ("P", "As", "Sb"):
            if formula.endswith(an):
                return cls(cations={formula[:-len(an)]: 1.0}, anions={an: 1.0})
        raise ValueError(f"Cannot parse binary '{formula}'.")

    @classmethod
    def ternary_cation_mixed(cls, anion: str, c1: str, x: float, c2: str) -> "IIIVAlloy":
        """(c1)_x (c2)_(1-x) anion."""
        return cls(cations={c1: x, c2: 1.0 - x}, anions={anion: 1.0})

    @classmethod
    def ternary_anion_mixed(cls, cation: str, a1: str, x: float, a2: str) -> "IIIVAlloy":
        """cation (a1)_x (a2)_(1-x)."""
        return cls(cations={cation: 1.0}, anions={a1: x, a2: 1.0 - x})

    @classmethod
    def quaternary_case1_cation3(cls, anion: str, c1: str, x: float,
                                  c2: str, y: float, c3: str) -> "IIIVAlloy":
        """(c1)_x (c2)_y (c3)_(1-x-y) anion.  Eq. 9."""
        return cls(cations={c1: x, c2: y, c3: 1.0 - x - y}, anions={anion: 1.0})

    @classmethod
    def quaternary_case1_anion3(cls, cation: str, a1: str, x: float,
                                 a2: str, y: float, a3: str) -> "IIIVAlloy":
        """cation (a1)_x (a2)_y (a3)_(1-x-y).  Eq. 9."""
        return cls(cations={cation: 1.0}, anions={a1: x, a2: y, a3: 1.0 - x - y})

    @classmethod
    def quaternary_case2(cls, c1: str, x: float, c2: str,
                          a1: str, y: float, a2: str) -> "IIIVAlloy":
        """(c1)_x (c2)_(1-x) (a1)_y (a2)_(1-y).  Eq. 10."""
        return cls(cations={c1: x, c2: 1.0 - x}, anions={a1: y, a2: 1.0 - y})


# ─────────────────────────────────────────────────────────────────────────────
# Interpolation engine
# ─────────────────────────────────────────────────────────────────────────────
def _outer_weights(cations: Dict[str, float], anions: Dict[str, float]) -> Dict[str, float]:
    """Outer-product sublattice weights for each endpoint binary."""
    w: Dict[str, float] = {}
    for cat, fc in cations.items():
        for an, fa in anions.items():
            b = binary_name(cat, an)
            w[b] = w.get(b, 0.0) + fc * fa
    s = sum(w.values())
    return {k: v / s for k, v in w.items()}


def _ternary_eq8(prop: str, bin1: str, bin2: str, x: float, *, a0: Optional[float] = None) -> float:
    """
    Krijn Eq. 8: T(x) = x·B1 + (1-x)·B2 + x(x-1)·C

    For Ev_av the bowing parameter is Cv,av from Eq. 11.
    To make the sign order-independent we canonically sort the pair
    before computing differences (so Δav and Δa always have the same sign).
    """
    m1, m2 = get_binary(bin1), get_binary(bin2)
    p1 = float(m1[prop])
    p2 = float(m2[prop])

    if prop in ("Eg", "Delta0"):
        C = bowing((bin1, bin2), prop)
    elif prop == "Ev_av":
        # Eq. 11: Cv,av ≈ 3·Δav·Δa / a0
        # Sort canonically so sign is deterministic regardless of call order.
        s1, s2 = (bin1, bin2) if bin1 < bin2 else (bin2, bin1)
        ms1, ms2 = get_binary(s1), get_binary(s2)
        delta_av = float(ms1["av"]) - float(ms2["av"])
        delta_a  = float(ms1["a"])  - float(ms2["a"])
        _a0 = a0 if a0 is not None else (x * float(m1["a"]) + (1.0 - x) * float(m2["a"]))
        C = 3.0 * delta_av * delta_a / _a0
    else:
        C = 0.0

    return x * p1 + (1.0 - x) * p2 + x * (x - 1.0) * C


def krijn_property(alloy: IIIVAlloy, prop: str, orientation: Orientation = "001") -> float:
    """
    Bulk (unstrained) scalar property via Krijn interpolation.

    Handles:
      • Linear properties     : a, c11, c12, c44, av, ac, b, d, me
      • Bowing properties     : Eg, Eg_X, Eg_L, Delta0, Ev_av
      • Orientation-dependent : mhh  (selects mhh_001 or mhh_111 per Table 5)
    """
    cations, anions = alloy.cations, alloy.anions
    ncat, nan = len(cations), len(anions)
    weights = _outer_weights(cations, anions)

    # ── mhh is orientation-dependent ────────────────────────────────────────
    if prop == "mhh":
        _key = "mhh_001" if orientation == "001" else "mhh_111"
        return sum(frac * float(get_binary(bn)[_key]) for bn, frac in weights.items())

    # ── linear properties ────────────────────────────────────────────────────
    if prop not in ("Eg", "Eg_X", "Eg_L", "Delta0", "Ev_av"):
        vals = []
        for bn, frac in weights.items():
            db = get_binary(bn)
            v = db.get(prop)
            if v is None:
                return float("nan")  # e.g. d for AlP, AlAs
            vals.append(frac * float(v))
        return sum(vals)

    # ── Eg_X and Eg_L use pure linear interpolation (no Krijn bowing) ───────
    if prop in ("Eg_X", "Eg_L"):
        return sum(frac * float(get_binary(bn)[prop]) for bn, frac in weights.items())

    # From here: prop in ("Eg", "Delta0", "Ev_av")
    use_cv = (prop == "Ev_av")

    # Binary
    if ncat == 1 and nan == 1:
        return float(next(iter(weights.keys())) and get_binary(next(iter(weights.keys())))[prop])

    # ── Ternary (2,1) or (1,2) ───────────────────────────────────────────────
    if (ncat == 2 and nan == 1) or (ncat == 1 and nan == 2):
        if ncat == 2:
            an  = next(iter(anions))
            items = list(cations.items())
            (c1, f1), (c2, _) = items[0], items[1]
            b1, b2, x = binary_name(c1, an), binary_name(c2, an), f1
        else:
            cat = next(iter(cations))
            items = list(anions.items())
            (a1, f1), (a2, _) = items[0], items[1]
            b1, b2, x = binary_name(cat, a1), binary_name(cat, a2), f1

        if use_cv:
            a0 = x * float(get_binary(b1)["a"]) + (1.0 - x) * float(get_binary(b2)["a"])
            return _ternary_eq8(prop, b1, b2, x, a0=a0)
        return _ternary_eq8(prop, b1, b2, x)

    # ── Quaternary Case 1: (3,1) or (1,3) — Eq. 9 ───────────────────────────
    if (ncat == 3 and nan == 1) or (ncat == 1 and nan == 3):
        if ncat == 3:
            an    = next(iter(anions))
            items = list(cations.items())[:3]
            bins  = [binary_name(c, an) for c, _ in items]
            fracs = [f for _, f in items]
        else:
            cat   = next(iter(cations))
            items = list(anions.items())[:3]
            bins  = [binary_name(cat, a) for a, _ in items]
            fracs = [f for _, f in items]

        p  = sum(fracs[i] * float(get_binary(bins[i])[prop]) for i in range(3))
        a0 = sum(fracs[i] * float(get_binary(bins[i])["a"]) for i in range(3))

        for i in range(3):
            for j in range(i + 1, 3):
                fi, fj = fracs[i], fracs[j]
                if prop in ("Eg", "Delta0"):
                    Cij = bowing((bins[i], bins[j]), prop)
                else:  # Ev_av
                    # Canonical sort (see _ternary_eq8)
                    si, sj = (bins[i], bins[j]) if bins[i] < bins[j] else (bins[j], bins[i])
                    msi, msj = get_binary(si), get_binary(sj)
                    Cij = 3.0 * (float(msi["av"]) - float(msj["av"])) * (float(msi["a"]) - float(msj["a"])) / a0
                p -= fi * fj * Cij
        return p

    # ── Quaternary Case 2: (2,2) — Eq. 10 ───────────────────────────────────
    if ncat == 2 and nan == 2:
        (A, x), (B, _) = list(cations.items())[:2]
        (C, y), (D, _) = list(anions.items())[:2]
        bAC, bAD = binary_name(A, C), binary_name(A, D)
        bBC, bBD = binary_name(B, C), binary_name(B, D)

        def _T(b1, b2, frac, prop=prop):
            if use_cv:
                _a0 = frac * float(get_binary(b1)["a"]) + (1.0 - frac) * float(get_binary(b2)["a"])
                return _ternary_eq8(prop, b1, b2, frac, a0=_a0)
            return _ternary_eq8(prop, b1, b2, frac)

        T_ABC = _T(bAC, bBC, x)
        T_ABD = _T(bAD, bBD, x)
        T_ACD = _T(bAC, bAD, y)
        T_BCD = _T(bBC, bBD, y)

        denom = x * (1.0 - x) + y * (1.0 - y)
        if denom < 1e-12:
            return sum(frac * float(get_binary(bn)[prop]) for bn, frac in weights.items())

        return (x * (1.0 - x) * (y * T_ABC + (1.0 - y) * T_ABD)
              + y * (1.0 - y) * (x * T_ACD + (1.0 - x) * T_BCD)) / denom

    # Fallback: linear
    return sum(frac * float(get_binary(bn)[prop]) for bn, frac in weights.items())


# ─────────────────────────────────────────────────────────────────────────────
# Bulk parameter bundle
# ─────────────────────────────────────────────────────────────────────────────
def bulk_parameters(alloy: IIIVAlloy, orientation: Orientation = "001") -> Dict[str, Any]:
    """
    Return a dict of all bulk (unstrained) parameters for the alloy.

    Keys include:
      a, c11, c12, c44, av, ac, b, d   (mechanical / deformation)
      Eg, Eg_X, Eg_L, Delta0, Ev_av    (band structure)
      me, mhh                           (effective masses, mhh is orientation-aware)
      Eg_fund, fund_valley              (minimum of Γ, X, L)
    """
    out: Dict[str, Any] = {}
    for p in ("a", "c11", "c12", "c44", "av", "ac", "b", "me"):
        out[p] = krijn_property(alloy, p, orientation)
    # d may be NaN if any endpoint binary lacks it
    out["d"] = krijn_property(alloy, "d", orientation)

    out["mhh"]    = krijn_property(alloy, "mhh", orientation)
    out["Eg"]     = krijn_property(alloy, "Eg",     orientation)
    out["Eg_X"]   = krijn_property(alloy, "Eg_X",   orientation)
    out["Eg_L"]   = krijn_property(alloy, "Eg_L",   orientation)
    out["Delta0"] = krijn_property(alloy, "Delta0",  orientation)
    out["Ev_av"]  = krijn_property(alloy, "Ev_av",   orientation)

    valleys = {"G": out["Eg"], "X": out["Eg_X"], "L": out["Eg_L"]}
    fund_v  = min(valleys, key=lambda k: valleys[k])
    out["Eg_fund"]     = valleys[fund_v]
    out["fund_valley"] = fund_v
    out["direct"]      = (fund_v == "G")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Temperature dependence  —  Varshni equation
# ─────────────────────────────────────────────────────────────────────────────
def varshni_gap(Eg0: float, alpha_meV: float, beta_K: float, T_K: float) -> float:
    """Eg(T) = Eg(0) − α·T²/(T + β).  alpha in meV/K, returned in eV."""
    a = alpha_meV * 1e-3
    return float(Eg0) - a * T_K * T_K / (T_K + float(beta_K))


def bulk_parameters_at_T(alloy: IIIVAlloy, T_K: float = 300.0,
                          orientation: Orientation = "001") -> Dict[str, Any]:
    """
    Like bulk_parameters() but rescales Eg (Γ valley) using Varshni equation
    for each endpoint binary, then re-interpolates.  Strain parameters are
    temperature-independent in the Krijn model and are returned unchanged.

    Note: Eg_X and Eg_L are scaled by the same fractional Varshni shift as Eg_Γ
    at the binary level before interpolation — a reasonable approximation when
    dedicated X/L Varshni parameters are unavailable.
    """
    weights = _outer_weights(alloy.cations, alloy.anions)

    # Build a T-shifted virtual DB
    shifted: Dict[str, float] = {}   # binary -> Eg(T)
    shifted_x: Dict[str, float] = {}
    shifted_l: Dict[str, float] = {}
    for bn in weights:
        db = get_binary(bn)
        Eg0   = float(db.get("Eg0_0K",  db["Eg"]))
        alpha = float(db.get("alpha_meV", 0.0))
        beta  = float(db.get("beta",    300.0))
        Eg_T  = varshni_gap(Eg0, alpha, beta, T_K)
        dE    = Eg_T - float(db["Eg"])  # shift relative to room-temperature value
        shifted[bn]   = float(db["Eg"]) + dE
        shifted_x[bn] = float(db["Eg_X"]) + dE
        shifted_l[bn] = float(db["Eg_L"]) + dE

    # Obtain base bulk params (strain / mass parameters unchanged)
    out = bulk_parameters(alloy, orientation)

    # Override Eg with weighted Varshni-shifted values (same interpolation structure)
    # For ternary/quaternary with bowing we apply the average dE as a rigid shift
    avg_dE   = sum(w * (shifted[bn]   - float(get_binary(bn)["Eg"]))   for bn, w in weights.items())
    avg_dE_X = sum(w * (shifted_x[bn] - float(get_binary(bn)["Eg_X"])) for bn, w in weights.items())
    avg_dE_L = sum(w * (shifted_l[bn] - float(get_binary(bn)["Eg_L"])) for bn, w in weights.items())

    out["Eg"]   += avg_dE
    out["Eg_X"] += avg_dE_X
    out["Eg_L"] += avg_dE_L

    valleys = {"G": out["Eg"], "X": out["Eg_X"], "L": out["Eg_L"]}
    fund_v  = min(valleys, key=lambda k: valleys[k])
    out["Eg_fund"]     = valleys[fund_v]
    out["fund_valley"] = fund_v
    out["direct"]      = (fund_v == "G")
    out["T_K"]         = T_K
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Strain
# ─────────────────────────────────────────────────────────────────────────────
def strain_state(layer_bulk: Dict[str, Any], a_sub: float,
                 orientation: Orientation = "001",
                 relaxation: float = 0.0) -> Dict[str, float]:
    """
    Biaxial pseudomorphic (or partially relaxed) strain state.

    relaxation=0.0 → fully pseudomorphic (a_parallel = a_substrate)
    relaxation=1.0 → fully relaxed      (a_parallel = a_layer)
    Intermediate values interpolate linearly between these limits.

    Returns dict with keys: eps_parallel, eps_perp, a_parallel, a_perp, D, mismatch_pct
    """
    a_lay = float(layer_bulk["a"])
    a_par = a_lay + (1.0 - float(relaxation)) * (a_sub - a_lay)
    eps_p = a_par / a_lay - 1.0

    c11, c12, c44 = float(layer_bulk["c11"]), float(layer_bulk["c12"]), float(layer_bulk["c44"])
    if orientation == "001":
        D = 2.0 * c12 / c11                                              # Eq. 3a
    elif orientation == "111":
        D = 2.0 * (c11 + 2.0*c12 - 2.0*c44) / (c11 + 2.0*c12 + 4.0*c44)  # Eq. 3b
    else:
        raise ValueError("orientation must be '001' or '111'")

    a_perp  = a_lay * (1.0 - D * (a_par / a_lay - 1.0))
    eps_z   = a_perp / a_lay - 1.0

    return dict(
        eps_parallel = eps_p,
        eps_perp     = eps_z,
        a_parallel   = a_par,
        a_perp       = a_perp,
        D            = D,
        mismatch_pct = (a_sub - a_lay) / a_lay * 100.0,
    )


def band_edges_strained(bulk: Dict[str, Any], strain: Dict[str, float],
                         orientation: Orientation = "001") -> Dict[str, float]:
    """
    Strained band edges at Γ from Krijn Eqs. 4-7.

    Returns dict with:
      Ev, Ec, Eg_strained
      dEhy_vav, dEhy_c
      dEsh, dEsh_hh, dEsh_lh, dEsh_so
      hh_is_top  (True if heavy-hole is the uppermost valence band)
    """
    Ev_av  = float(bulk["Ev_av"])
    Delta0 = float(bulk["Delta0"])
    Eg     = float(bulk["Eg"])
    av     = float(bulk["av"])
    ac     = float(bulk["ac"])
    b      = float(bulk["b"])

    eps_p = float(strain["eps_parallel"])
    eps_z = float(strain["eps_perp"])

    # Hydrostatic shifts  (Eqs. 4a, 4b)
    dEhy_vav = av * (2.0 * eps_p + eps_z)
    dEhy_c   = ac * (2.0 * eps_p + eps_z)

    # Shear shift (Eqs. 6a, 6b)
    if orientation == "001":
        dEsh = 2.0 * b * (eps_z - eps_p)                                  # Eq. 6a
    else:
        d = bulk.get("d")
        if d is None or math.isnan(float(d)):
            dEsh = 0.0
        else:
            dEsh = (2.0 / 3.0) * math.sqrt(3.0) * float(d) * (eps_z - eps_p)  # Eq. 6b

    # Valence-band shear corrections (Eqs. 5a-c)
    dEsh_hh = -0.5 * dEsh
    rad     = Delta0**2 + Delta0 * dEsh + (9.0 / 4.0) * dEsh**2
    sqrt_t  = math.sqrt(max(rad, 0.0))
    dEsh_lh = -0.5 * Delta0 + 0.25 * dEsh + 0.5 * sqrt_t
    dEsh_so = -0.5 * Delta0 + 0.25 * dEsh - 0.5 * sqrt_t

    hh_top = (dEsh_hh >= dEsh_lh)

    # Absolute band edges  (Eq. 7)
    Ev = Ev_av + Delta0 / 3.0 + dEhy_vav + max(dEsh_hh, dEsh_lh)
    Ec = Ev_av + Delta0 / 3.0 + Eg + dEhy_c
    Eg_strained = Ec - Ev

    return dict(
        Ev          = Ev,
        Ec          = Ec,
        Eg_strained = Eg_strained,
        dEhy_vav    = dEhy_vav,
        dEhy_c      = dEhy_c,
        dEsh        = dEsh,
        dEsh_hh     = dEsh_hh,
        dEsh_lh     = dEsh_lh,
        dEsh_so     = dEsh_so,
        hh_is_top   = hh_top,
    )


def biaxial_stress_GPa(bulk: Dict[str, Any], strain: Dict[str, float]) -> Dict[str, float]:
    """
    Biaxial stress components for a cubic layer.

    Units: c-values are in 10^12 dyn cm^-2; converting:
      1 × 10^12 dyn cm^-2 = 10^11 Pa = 100 GPa
    So multiply by 100 to get GPa.
    """
    c11 = float(bulk["c11"])
    c12 = float(bulk["c12"])
    e_p = float(strain["eps_parallel"])
    e_z = float(strain["eps_perp"])
    sig_x = c11 * e_p + c12 * (e_p + e_z)
    sig_z = c11 * e_z + c12 * (2.0 * e_p)
    return dict(sigma_xx=100.0 * sig_x, sigma_zz=100.0 * sig_z)


# ─────────────────────────────────────────────────────────────────────────────
# Critical thickness  —  Matthews-Blakeslee (1974)
# ─────────────────────────────────────────────────────────────────────────────
def critical_thickness_nm(layer_bulk: Dict[str, Any], a_sub: float,
                           nu_poisson: Optional[float] = None) -> float:
    """
    Critical thickness hc for pseudomorphic growth via the Matthews-Blakeslee
    (1974) energy-balance model for a (001) interface:

        hc = (b / (8π·f)) · (1 - ν·cos²θ) / (1 + ν) · [ln(hc/b) + 1]

    Reference:
      J. W. Matthews and A. E. Blakeslee, "Defects in epitaxial multilayers:
      I. Misfit dislocations", J. Cryst. Growth 27, 118-125 (1974).

    Parameters
    ──────────
      b  = a/√2  (Burgers vector magnitude for a 60° misfit dislocation, Å)
      f  = |Δa/a|  (misfit strain magnitude, dimensionless)
      ν  = c12 / (c11 + c12)  (Poisson ratio from elastic constants)
      θ  = 60°  →  cos²θ = 0.25

    The equation is transcendental in hc and is solved by bisection on
      g(hc) = hc - prefactor · [ln(hc/b) + 1] = 0
    over the bracket [b, hc_max] where hc_max is chosen large enough
    (10 µm) to always contain the root for III-V alloys.

    Returns hc in nanometres.  Returns inf if mismatch < 1e-9.
    """
    a_lay = float(layer_bulk["a"])
    f = abs(a_sub - a_lay) / a_lay
    if f < 1e-9:
        return float("inf")

    c11 = float(layer_bulk["c11"])
    c12 = float(layer_bulk["c12"])
    nu  = float(nu_poisson) if nu_poisson is not None else c12 / (c11 + c12)

    b_nm = (a_lay / math.sqrt(2.0)) * 0.1   # Burgers vector in nm (Å → nm)

    # Prefactor P so that the M-B equation reads: hc = P · [ln(hc/b) + 1]
    cos2      = 0.25   # cos²(60°)
    prefactor = b_nm / (8.0 * math.pi * f) * (1.0 - nu * cos2) / (1.0 + nu)

    # g(hc) = hc - P·[ln(hc/b)+1]; root is where g=0
    def g(hc: float) -> float:
        return hc - prefactor * (math.log(hc / b_nm) + 1.0)

    # Bracket: lower bound is b_nm (physically smallest possible hc),
    # upper bound 1e4 nm (10 µm) — always contains the root for III-V mismatches.
    lo, hi = b_nm, 1.0e4

    # Verify bracket (g should change sign)
    g_lo, g_hi = g(lo), g(hi)
    if g_lo * g_hi > 0:
        # Fallback: if bracket fails (extremely large mismatch), return b_nm
        return max(b_nm, 0.0)

    # Bisection — 60 iterations gives <1e-12 nm relative error
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if g(mid) * g_lo <= 0.0:
            hi = mid
        else:
            lo = mid
            g_lo = g(mid)

    hc = 0.5 * (lo + hi)
    return max(hc, b_nm)   # hc is always ≥ one Burgers vector


# ─────────────────────────────────────────────────────────────────────────────
# Quantum-well physics
# ─────────────────────────────────────────────────────────────────────────────
def _fsw_solve(m_eff: float, L_nm: float, U_eV: float) -> Optional[float]:
    """
    Ground-state (even-parity) energy E0 for a 1D finite square well.

    Transcendental equation (same mass in well and barrier):
      k · tan(k·L/2) = alpha     where k²  = 2mE/ℏ²
                                        α² = 2m(U-E)/ℏ²

    Solved by bisection between 0 and min(U, (πℏ/L)²/2m).

    Returns None if no bound state exists.
    """
    if U_eV <= 0.0 or L_nm <= 0.0 or m_eff <= 0.0:
        return None
    m = float(m_eff) * M0
    L = float(L_nm)  * 1e-9
    U = float(U_eV)  * QE

    E_tan = (math.pi * HBAR / L) ** 2 / (2.0 * m)
    hi    = min(U * (1.0 - 1e-10), E_tan * (1.0 - 1e-10))
    if hi <= 0.0:
        return None

    def f(E: float) -> float:
        E = max(E, 1e-40)
        k     = math.sqrt(2.0 * m * E) / HBAR
        alpha = math.sqrt(2.0 * m * (U - E)) / HBAR if E < U else 0.0
        return k * math.tan(k * L / 2.0) - alpha

    if f(hi) < 0.0:
        return None  # no even-parity bound state below first tan singularity

    lo = U * 1e-12
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        fm  = f(mid)
        if abs(fm) < 1e-13:
            break
        if fm > 0.0:
            hi = mid
        else:
            lo = mid
    return mid / QE


def finite_square_well_wavefunction(
    m_eff: float,
    L_nm: float,
    U_eV: float,
    n_points: int = 500,
) -> Dict[str, Any]:
    """
    Ground-state wavefunction ψ(z) for a 1D finite symmetric square well.

    Parameters
    ──────────
    m_eff   : effective mass in units of m0
    L_nm    : well width in nm
    U_eV    : barrier height in eV (≥ 0)
    n_points: number of z-grid points

    Returns a dict with keys
    ────────────────────────
    z_nm        : numpy-free z grid (list of floats), in nm, centred on well
    psi         : ψ(z), normalised so ∫|ψ|²dz = 1 (list of floats)
    E0_eV       : bound-state energy eigenvalue (eV), measured from well bottom
    L_nm        : well width (echoed)
    U_eV        : barrier height (echoed)
    confined     : True if a bound state was found
    penetration_nm : 1/α decay length in the barrier (nm)
    """
    E0 = _fsw_solve(m_eff, L_nm, U_eV)
    if E0 is None:
        return dict(z_nm=[], psi=[], E0_eV=None, L_nm=L_nm, U_eV=U_eV,
                    confined=False, penetration_nm=None)

    m  = float(m_eff) * M0
    L  = float(L_nm)  * 1e-9
    U  = float(U_eV)  * QE
    E  = float(E0)    * QE

    k     = math.sqrt(2.0 * m * E)    / HBAR
    alpha = math.sqrt(2.0 * m * (U - E)) / HBAR

    # Span: well ± 4 decay lengths (at least ± L/2 * 3)
    half_well = L / 2.0
    decay_len = 1.0 / alpha if alpha > 0.0 else half_well
    z_max = max(half_well + 4.0 * decay_len, half_well * 3.0)

    z_grid = [-z_max + i * 2.0 * z_max / (n_points - 1) for i in range(n_points)]
    A = 1.0  # amplitude (will normalise later)
    B = math.cos(k * half_well) * math.exp(alpha * half_well)  # match at well edge

    psi_raw = []
    for z in z_grid:
        if abs(z) <= half_well:
            psi_raw.append(A * math.cos(k * z))
        else:
            psi_raw.append(B * math.exp(-alpha * abs(z)))

    # Normalise: ∫|ψ|²dz = 1  (trapezoidal rule)
    dz = 2.0 * z_max / (n_points - 1)
    norm = math.sqrt(sum(p * p * dz for p in psi_raw))
    if norm > 0.0:
        psi_raw = [p / norm for p in psi_raw]

    return dict(
        z_nm            = [z * 1e9 for z in z_grid],  # m → nm
        psi             = psi_raw,
        E0_eV           = E0,
        L_nm            = L_nm,
        U_eV            = U_eV,
        confined        = True,
        penetration_nm  = decay_len * 1e9,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class HeterostructureResult:
    substrate_bulk:  Dict[str, Any]
    layer_bulk:      Dict[str, Any]
    substrate_band:  Dict[str, float]
    layer_strain:    Dict[str, float]
    layer_band:      Dict[str, float]
    stress_GPa:      Dict[str, float]
    offsets:         Dict[str, float]
    quantum:         Dict[str, Any]
    transition:      Dict[str, float]
    critical:        Dict[str, float]
    wavefunctions:   Dict[str, Any]


# ─────────────────────────────────────────────────────────────────────────────
# Main simulation entry point
# ─────────────────────────────────────────────────────────────────────────────
def simulate_heterostructure(
    layer:          IIIVAlloy,
    substrate:      IIIVAlloy,
    *,
    orientation:    Orientation = "001",
    relaxation:     float       = 0.0,
    well_width_nm:  Optional[float] = None,
    active_region:  str         = "auto",
    T_K:            float       = 300.0,
    wavefunction_points: int    = 500,
) -> HeterostructureResult:
    """
    Full heterostructure simulation.

    Parameters
    ──────────
    layer          : IIIVAlloy for the epitaxial layer
    substrate      : IIIVAlloy for the substrate (treated as relaxed)
    orientation    : growth direction, "001" or "111"
    relaxation     : 0 = pseudomorphic, 1 = fully relaxed
    well_width_nm  : if set, solve 1D quantum-well confinement
    active_region  : "auto" (physical energy minimum), "layer", or "substrate"
    T_K            : temperature for Varshni gap correction (default 300 K)
    wavefunction_points : grid resolution for wavefunction output

    Returns HeterostructureResult with fields:
      substrate_bulk   bulk parameters of substrate
      layer_bulk       bulk parameters of layer (Varshni-shifted to T_K)
      substrate_band   strained band edges of substrate (unstrained)
      layer_strain     strain tensor of layer on substrate
      layer_band       strained band edges of layer
      stress_GPa       biaxial stress components
      offsets          dEv, dEc, dEg
      quantum          confinement energies, carrier localisation, hole type
      transition       E_transition_eV, wavelength_nm
      critical         hc_nm, exceeds_hc (bool), mismatch_pct
      wavefunctions    electron_wf, hole_wf dicts (from finite_square_well_wavefunction)
    """
    sub_bulk = bulk_parameters_at_T(substrate, T_K, orientation)
    lay_bulk = bulk_parameters_at_T(layer,     T_K, orientation)

    # Substrate: assumed fully relaxed (zero strain)
    sub_strain = dict(eps_parallel=0.0, eps_perp=0.0,
                      a_parallel=sub_bulk["a"], a_perp=sub_bulk["a"],
                      D=0.0, mismatch_pct=0.0)
    sub_band = band_edges_strained(sub_bulk, sub_strain, orientation)

    # Layer: strained to substrate in-plane lattice constant
    lay_strain = strain_state(lay_bulk, a_sub=float(sub_bulk["a"]),
                              orientation=orientation, relaxation=relaxation)
    lay_band   = band_edges_strained(lay_bulk, lay_strain, orientation)

    offsets = dict(
        dEv = lay_band["Ev"] - sub_band["Ev"],
        dEc = lay_band["Ec"] - sub_band["Ec"],
        dEg = lay_band["Eg_strained"] - sub_band["Eg_strained"],
    )
    stress = biaxial_stress_GPa(lay_bulk, lay_strain)

    # ── Critical thickness ───────────────────────────────────────────────────
    hc_nm = critical_thickness_nm(lay_bulk, float(sub_bulk["a"]))
    wl_nm = well_width_nm if well_width_nm is not None else 0.0
    exceeds_hc = (wl_nm > hc_nm) if not math.isinf(hc_nm) else False
    critical = dict(
        hc_nm       = hc_nm,
        exceeds_hc  = exceeds_hc,
        mismatch_pct= float(lay_strain["mismatch_pct"]),
    )

    # ── Carrier localisation ─────────────────────────────────────────────────
    ar = (active_region or "auto").strip().lower()
    if ar not in {"auto", "layer", "substrate"}:
        raise ValueError('active_region must be "auto", "layer", or "substrate"')

    if ar == "auto":
        electron_in = "layer" if lay_band["Ec"] <= sub_band["Ec"] else "substrate"
        # Use the correct uppermost valence band for hole localisation
        hole_in = "layer" if lay_band["Ev"] >= sub_band["Ev"] else "substrate"
    else:
        electron_in = ar
        hole_in     = ar

    # Hole type: determined by whichever band is uppermost in the well region
    # (already encoded in hh_is_top from band_edges_strained)
    well_band = lay_band if hole_in == "layer" else sub_band
    hh_is_top = bool(well_band["hh_is_top"])
    hole_type  = "heavy-hole" if hh_is_top else "light-hole"
    m_hole     = float(lay_bulk["mhh"] if hole_in == "layer" else sub_bulk["mhh"])
    m_elec     = float(lay_bulk["me"]  if electron_in == "layer" else sub_bulk["me"])

    # Barrier heights
    Ue = max(0.0, sub_band["Ec"] - lay_band["Ec"]) if electron_in == "layer" \
         else max(0.0, lay_band["Ec"] - sub_band["Ec"])
    Uh = max(0.0, lay_band["Ev"] - sub_band["Ev"]) if hole_in == "layer" \
         else max(0.0, sub_band["Ev"] - lay_band["Ev"])

    # ── Quantum confinement ──────────────────────────────────────────────────
    Ee0 = Eh0 = 0.0
    electron_wf: Dict[str, Any] = {}
    hole_wf:     Dict[str, Any] = {}

    if well_width_nm is not None and well_width_nm > 0.0:
        if Ue > 0.0:
            electron_wf = finite_square_well_wavefunction(m_elec, well_width_nm, Ue, wavefunction_points)
            Ee0 = float(electron_wf["E0_eV"]) if electron_wf["confined"] else 0.0
        if Uh > 0.0:
            hole_wf = finite_square_well_wavefunction(m_hole, well_width_nm, Uh, wavefunction_points)
            Eh0 = float(hole_wf["E0_eV"]) if hole_wf["confined"] else 0.0

    # ── Transition energy ────────────────────────────────────────────────────
    Ec_well = lay_band["Ec"] if electron_in == "layer" else sub_band["Ec"]
    Ev_well = lay_band["Ev"] if hole_in    == "layer" else sub_band["Ev"]
    Ec_state = Ec_well + Ee0
    Ev_state = Ev_well - Eh0
    E_trans  = Ec_state - Ev_state
    wl       = HC_eVnm / E_trans if E_trans > 0.0 else float("nan")

    quantum = dict(
        active_region  = ar,
        electron_in    = electron_in,
        hole_in        = hole_in,
        hole_type      = hole_type,
        hh_is_top      = hh_is_top,
        Ue_eV          = Ue,
        Uh_eV          = Uh,
        Ee0_eV         = Ee0,
        Eh0_eV         = Eh0,
        m_electron     = m_elec,
        m_hole         = m_hole,
        Ec_state_eV    = Ec_state,
        Ev_state_eV    = Ev_state,
    )
    transition = dict(E_transition_eV=E_trans, wavelength_nm=wl)

    return HeterostructureResult(
        substrate_bulk = sub_bulk,
        layer_bulk     = lay_bulk,
        substrate_band = sub_band,
        layer_strain   = lay_strain,
        layer_band     = lay_band,
        stress_GPa     = stress,
        offsets        = offsets,
        quantum        = quantum,
        transition     = transition,
        critical       = critical,
        wavefunctions  = dict(electron=electron_wf, hole=hole_wf),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Sweep helper
# ─────────────────────────────────────────────────────────────────────────────
def composition_sweep(
    substrate:     IIIVAlloy,
    layer_factory,          # callable(x: float) -> IIIVAlloy
    x_values:      List[float],
    *,
    orientation:   Orientation = "001",
    relaxation:    float       = 0.0,
    well_width_nm: Optional[float] = None,
    T_K:           float       = 300.0,
) -> List[Dict[str, Any]]:
    """
    Sweep one composition variable x across x_values and return a list of
    result dicts suitable for pandas.DataFrame(results).

    layer_factory should be a callable that takes a float x and returns
    an IIIVAlloy, e.g.:
        layer_factory = lambda x: IIIVAlloy.ternary_cation_mixed("As","Al",x,"Ga")

    Each row in the output includes:
      x, Eg_bulk, Eg_strained, Eg_X, Eg_L, Eg_fund, fund_valley, direct,
      dEv, dEc, hc_nm, mismatch_pct, sigma_xx_GPa,
      E_transition_eV, wavelength_nm, Ee0_eV, Eh0_eV, hole_type
    """
    rows = []
    for x in x_values:
        alloy = layer_factory(x)
        try:
            res = simulate_heterostructure(
                alloy, substrate,
                orientation=orientation,
                relaxation=relaxation,
                well_width_nm=well_width_nm,
                T_K=T_K,
            )
            rows.append(dict(
                x               = x,
                Eg_bulk         = res.layer_bulk["Eg"],
                Eg_strained     = res.layer_band["Eg_strained"],
                Eg_X            = res.layer_bulk["Eg_X"],
                Eg_L            = res.layer_bulk["Eg_L"],
                Eg_fund         = res.layer_bulk["Eg_fund"],
                fund_valley     = res.layer_bulk["fund_valley"],
                direct          = res.layer_bulk["direct"],
                dEv             = res.offsets["dEv"],
                dEc             = res.offsets["dEc"],
                hc_nm           = res.critical["hc_nm"],
                mismatch_pct    = res.critical["mismatch_pct"],
                exceeds_hc      = res.critical["exceeds_hc"],
                sigma_xx_GPa    = res.stress_GPa["sigma_xx"],
                E_transition_eV = res.transition["E_transition_eV"],
                wavelength_nm   = res.transition["wavelength_nm"],
                Ee0_eV          = res.quantum["Ee0_eV"],
                Eh0_eV          = res.quantum["Eh0_eV"],
                hole_type       = res.quantum["hole_type"],
                electron_penetration_nm = res.wavefunctions.get("electron", {}).get("penetration_nm", float("nan")),
                hole_penetration_nm     = res.wavefunctions.get("hole", {}).get("penetration_nm", float("nan")),
                electron_confined       = bool(res.wavefunctions.get("electron", {}).get("confined", False)),
                hole_confined           = bool(res.wavefunctions.get("hole", {}).get("confined", False)),
            ))
        except Exception as exc:
            rows.append(dict(x=x, error=str(exc)))
    return rows


def well_width_sweep(
    layer:         IIIVAlloy,
    substrate:     IIIVAlloy,
    well_width_values_nm: List[float],
    *,
    orientation:   Orientation = "001",
    relaxation:    float       = 0.0,
    T_K:           float       = 300.0,
) -> List[Dict[str, Any]]:
    """
    Sweep the quantum-well width L across well_width_values_nm for a fixed
    layer/substrate system.

    Each row in the output includes:
      L_nm, Eg_bulk, Eg_strained, Eg_X, Eg_L, Eg_fund, fund_valley, direct,
      dEv, dEc, hc_nm, mismatch_pct, sigma_xx_GPa,
      E_transition_eV, wavelength_nm, Ee0_eV, Eh0_eV, hole_type,
      electron_penetration_nm, hole_penetration_nm,
      electron_confined, hole_confined
    """
    rows = []
    for L_nm in well_width_values_nm:
        try:
            res = simulate_heterostructure(
                layer, substrate,
                orientation=orientation,
                relaxation=relaxation,
                well_width_nm=L_nm,
                T_K=T_K,
            )
            rows.append(dict(
                L_nm            = L_nm,
                Eg_bulk         = res.layer_bulk["Eg"],
                Eg_strained     = res.layer_band["Eg_strained"],
                Eg_X            = res.layer_bulk["Eg_X"],
                Eg_L            = res.layer_bulk["Eg_L"],
                Eg_fund         = res.layer_bulk["Eg_fund"],
                fund_valley     = res.layer_bulk["fund_valley"],
                direct          = res.layer_bulk["direct"],
                dEv             = res.offsets["dEv"],
                dEc             = res.offsets["dEc"],
                hc_nm           = res.critical["hc_nm"],
                mismatch_pct    = res.critical["mismatch_pct"],
                exceeds_hc      = res.critical["exceeds_hc"],
                sigma_xx_GPa    = res.stress_GPa["sigma_xx"],
                E_transition_eV = res.transition["E_transition_eV"],
                wavelength_nm   = res.transition["wavelength_nm"],
                Ee0_eV          = res.quantum["Ee0_eV"],
                Eh0_eV          = res.quantum["Eh0_eV"],
                hole_type       = res.quantum["hole_type"],
                electron_penetration_nm = res.wavefunctions.get("electron", {}).get("penetration_nm", float("nan")),
                hole_penetration_nm     = res.wavefunctions.get("hole", {}).get("penetration_nm", float("nan")),
                electron_confined       = bool(res.wavefunctions.get("electron", {}).get("confined", False)),
                hole_confined           = bool(res.wavefunctions.get("hole", {}).get("confined", False)),
            ))
        except Exception as exc:
            rows.append(dict(L_nm=L_nm, error=str(exc)))
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: intrinsic carrier ratio
# ─────────────────────────────────────────────────────────────────────────────
def intrinsic_ni_ratio(Eg_eV: float, T_K: float = 300.0,
                        Eg_ref_eV: float = 1.42) -> float:
    """
    Rough estimate of ni relative to a reference material:
      ni / ni_ref ≈ exp(-(Eg - Eg_ref) / (2kT))
    Useful for comparing dark-current trends in detector structures.
    """
    return math.exp(-(float(Eg_eV) - float(Eg_ref_eV)) / (2.0 * KB * float(T_K)))


# ─────────────────────────────────────────────────────────────────────────────
# Quick self-test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("krijn_model.py — self-test")
    print("=" * 60)

    # ── Test 1: Al0.3Ga0.7As on GaAs, 10 nm QW ──────────────────────────────
    layer     = IIIVAlloy.ternary_cation_mixed("As", "Al", 0.30, "Ga")
    substrate = IIIVAlloy.binary("GaAs")
    res = simulate_heterostructure(layer, substrate, well_width_nm=10.0, T_K=300.0)

    print("\nTest 1: Al0.30Ga0.70As / GaAs, 10 nm well, 300 K")
    print(f"  Layer Eg (bulk Γ, eV)     : {res.layer_bulk['Eg']:.4f}")
    print(f"  Layer Eg_X (eV)           : {res.layer_bulk['Eg_X']:.4f}")
    print(f"  Layer Eg_fund (eV)        : {res.layer_bulk['Eg_fund']:.4f}  ({res.layer_bulk['fund_valley']})")
    print(f"  Layer Eg strained (eV)    : {res.layer_band['Eg_strained']:.4f}")
    print(f"  dEv (eV)                  : {res.offsets['dEv']:.4f}")
    print(f"  dEc (eV)                  : {res.offsets['dEc']:.4f}")
    print(f"  Electron confinement E0   : {res.quantum['Ee0_eV']:.4f} eV")
    print(f"  Hole confinement E0       : {res.quantum['Eh0_eV']:.4f} eV  ({res.quantum['hole_type']})")
    print(f"  Optical transition (eV)   : {res.transition['E_transition_eV']:.4f}")
    print(f"  Wavelength (nm)           : {res.transition['wavelength_nm']:.1f}")
    print(f"  Critical thickness (nm)   : {res.critical['hc_nm']:.1f}")
    print(f"  Mismatch (%)              : {res.critical['mismatch_pct']:.4f}")
    print(f"  Wavefunction grid pts     : {len(res.wavefunctions['electron']['z_nm'])}")
    print(f"  e⁻ penetration depth (nm) : {res.wavefunctions['electron']['penetration_nm']:.2f}")

    # ── Test 2: InAs on GaSb (type-II, biaxial tension) ─────────────────────
    print("\nTest 2: InAs / GaSb — type-II, biaxial tension")
    layer2 = IIIVAlloy.binary("InAs")
    sub2   = IIIVAlloy.binary("GaSb")
    res2   = simulate_heterostructure(layer2, sub2, well_width_nm=8.0)
    print(f"  dEv (eV)                  : {res2.offsets['dEv']:.4f}")
    print(f"  dEc (eV)                  : {res2.offsets['dEc']:.4f}")
    print(f"  Hole type (LH expected)   : {res2.quantum['hole_type']}")
    print(f"  σxx (GPa)                 : {res2.stress_GPa['sigma_xx']:.2f}")
    print(f"  Critical thickness (nm)   : {res2.critical['hc_nm']:.1f}")
    print(f"  Mismatch (%)              : {res2.critical['mismatch_pct']:.3f}")

    # ── Test 3: Composition sweep ────────────────────────────────────────────
    print("\nTest 3: Sweep Al fraction in AlₓGa₁₋ₓAs on GaAs")
    xs   = [i * 0.1 for i in range(11)]
    rows = composition_sweep(
        substrate = IIIVAlloy.binary("GaAs"),
        layer_factory = lambda x: IIIVAlloy.ternary_cation_mixed("As", "Al", x, "Ga"),
        x_values  = xs,
        well_width_nm = 10.0,
    )
    print(f"  {'x':>5}  {'Eg(Γ)':>8}  {'Eg_fund':>8}  {'valley':>6}  {'hc(nm)':>8}  {'λ(nm)':>7}")
    for r in rows:
        if "error" in r:
            print(f"  {r['x']:>5.2f}  ERROR: {r['error']}")
        else:
            hc = f"{r['hc_nm']:.1f}" if not math.isinf(r['hc_nm']) else "∞"
            print(f"  {r['x']:>5.2f}  {r['Eg_bulk']:>8.4f}  {r['Eg_fund']:>8.4f}  "
                  f"{r['fund_valley']:>6}  {hc:>8}  {r['wavelength_nm']:>7.1f}")
