from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from biella_model_core import compute_full_lda_score, sanitize_case_inputs
except ModuleNotFoundError:
    from GUI.biella_model_core import compute_full_lda_score, sanitize_case_inputs


GUI_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = GUI_ROOT.parent
LOCAL_MODEL_ROOT = GUI_ROOT / "models"
L0 = 1000.0
F_SCREW_EQ = 235.6

GAP_FEATURE_ORDER = [
    "L_over_L0",
    "L_over_H",
    "Hc_over_H",
    "Hb_over_L",
    "Bc_over_Hb",
    "Bb_over_Bc",
    "tCLT_over_Hc",
    "rho_sb",
    "rho_sc",
    "fc_over_fscrew_eq",
    "fy_over_fc",
    "rho_c",
    "rho_t",
    "rho_b",
    "nu",
    "q_over_fcL",
]

DEFAULT_DRIFT_PERCENT = np.linspace(0.0, 3.0, 151, dtype=float)

# Reduced gap model of the paper (section "Estimation of the gap demand").
# g(delta) = m1*delta                     for delta <= k*
#          = m1*k* + m2*(delta - k*)      for delta >  k*,  delta = drift in %, g = normal relative displacement / span.
# m1 is predicted by CatBoost; k* and m2* are regime constants. The regime is selected with the full
# 16-variable discriminant d_full: beams -> closing regime if d_full > 0; columns -> closing regime if d_full <= 0.
# Beam regimes: two-component Gaussian mixture on the fitted m2 (training set, BIC minimum at K = 2).
GAP_M1_MODEL_FILENAMES = {
    "beam": "CatBoostRegressor_beams_bil_m1_model_bundle.pkl",
    "column": "CatBoostRegressor_cols_bil_m1_model_bundle.pkl",
}
GAP_REGIME_CONSTANTS = {
    "beam": {"closing": {"knee": 0.96, "m2": -5.49e-3}, "other": {"knee": 1.06, "m2": 1.13e-4}},
    "column": {"closing": {"knee": 1.18, "m2": -1.01e-2}, "other": {"knee": 1.18, "m2": 5.70e-4}},
}
SPAN = {"beam": "L", "column": "H"}
DEFAULT_TARGET_DRIFT = 2.0      # % drift used for the design clearance
DEFAULT_MARGIN_MM = 10.0        # additive margin Delta [mm]
HF_GAP_MM = 20.0                # clearance used in the high-fidelity model (contact not modelled)

GAP_LABELS_HTML = {"knee": "k<sup>*</sup>", "m1": "m<sub>1</sub>", "m2": "m<sub>2</sub><sup>*</sup>"}
GAP_UNITS = {"knee": "%", "m1": "-/%", "m2": "-/%"}
GAP_MEMBER_TITLES = {"beam": "Beam interfaces (top/bottom)", "column": "Column interfaces (left/right)"}


def get_gap_label_html(name: str, include_unit: bool = False) -> str:
    label = GAP_LABELS_HTML.get(name, name)
    unit = GAP_UNITS.get(name, "")
    return f"{label} [{unit}]" if include_unit and unit else label


@lru_cache(maxsize=1)
def load_gap_models() -> dict[str, Any]:
    models: dict[str, Any] = {}
    for member, file_name in GAP_M1_MODEL_FILENAMES.items():
        path = LOCAL_MODEL_ROOT / file_name
        if not path.exists():
            raise FileNotFoundError(f"Gap model file not found: {path}")
        with path.open("rb") as stream:
            models[member] = pickle.load(stream)
    return models


def _build_gap_feature_frame(values: Mapping[str, Any]) -> pd.DataFrame:
    case = sanitize_case_inputs(values)
    fc_abs = abs(float(case["fc"]))
    if fc_abs == 0.0:
        raise ValueError("fc must be nonzero.")

    n_sb = max(1, int(round(float(case["L"]) / float(case["s_sb"]))))
    n_sc = max(1, int(round(float(case["H"]) / float(case["s_sc"]))))
    feature_row = {
        "L_over_L0": float(case["L"]) / L0,
        "L_over_H": float(case["L"]) / float(case["H"]),
        "Hc_over_H": float(case["Hc"]) / float(case["H"]),
        "Hb_over_L": float(case["Hb"]) / float(case["L"]),
        "Bc_over_Hb": float(case["Bc"]) / float(case["Hb"]),
        "Bb_over_Bc": float(case["Bb"]) / float(case["Bc"]),
        "tCLT_over_Hc": float(case["t_CLT"]) / float(case["Hc"]),
        "rho_sb": float(n_sb) / float(case["L"]),
        "rho_sc": float(n_sc) / float(case["H"]),
        "fc_over_fscrew_eq": fc_abs / F_SCREW_EQ,
        "fy_over_fc": float(case["fy"]) / fc_abs,
        "rho_c": case["rho_c"] / 100.0,
        "rho_t": case["rho_t"] / 100.0,
        "rho_b": (case["rho_t"] / 100.0) ** 2 / (case["rho_b"] / 100.0),  # training definition, see biella_model_core
        "nu": case["eta"] / 100.0,
        "q_over_fcL": float(case["q"]) / (fc_abs * float(case["L"])),
    }
    frame = pd.DataFrame([feature_row], columns=GAP_FEATURE_ORDER)
    frame = frame.replace([np.inf, -np.inf], np.nan)
    if frame.isna().any().any():
        raise ValueError("Non-finite engineered feature for the gap models.")
    return frame


def _predict_gap_bundle(bundle: Any, features: pd.DataFrame) -> np.ndarray:
    if isinstance(bundle, dict) and "model" in bundle:
        feature_columns = bundle.get("feature_columns", list(features.columns))
        ordered = features.loc[:, feature_columns]
        model_input: Any = ordered
        if bundle.get("scaler") is not None:
            model_input = bundle["scaler"].transform(ordered)
        return np.asarray(bundle["model"].predict(model_input), dtype=float)
    return np.asarray(bundle.predict(features), dtype=float)


def build_gap_curve_points(prediction_row: Mapping[str, Any], drift_percent: np.ndarray | None = None) -> pd.DataFrame:
    drift = DEFAULT_DRIFT_PERCENT if drift_percent is None else np.asarray(drift_percent, dtype=float)
    knee, m1, m2 = (float(prediction_row[k]) for k in ("knee", "m1", "m2"))
    g = np.where(drift <= knee, m1 * drift, m1 * knee + m2 * (drift - knee))
    return pd.DataFrame({"drift_percent": drift, "gap_response": g,
                         "closure_mm": np.clip(-g, 0.0, None) * float(prediction_row["span_mm"])})


def required_clearance_mm(curve: pd.DataFrame, target_drift: float, margin_mm: float) -> float:
    """G = span * max_{0 <= delta <= delta_t} [-g(delta)]_+ + Delta."""
    within = curve["drift_percent"].to_numpy() <= target_drift + 1e-12
    return float(curve["closure_mm"].to_numpy()[within].max()) + float(margin_mm)


def contact_drift(curve: pd.DataFrame, clearance_mm: float) -> float | None:
    """First drift at which the predicted closure reaches the clearance (None if not within 3 %)."""
    hit = curve["closure_mm"].to_numpy() >= clearance_mm
    return float(curve["drift_percent"].to_numpy()[np.argmax(hit)]) if hit.any() else None


def predict_gap_parameters(
    values: Mapping[str, Any],
    target_drift: float = DEFAULT_TARGET_DRIFT,
    margin_mm: float = DEFAULT_MARGIN_MM,
    all_beams_closing: bool = False,
) -> dict[str, Any]:
    case = sanitize_case_inputs(values)
    feature_frame = _build_gap_feature_frame(values)
    models = load_gap_models()
    d_full = compute_full_lda_score(feature_frame.iloc[0])
    result: dict[str, Any] = {"features": feature_frame.copy(), "d_full": d_full,
                              "target_drift": float(target_drift), "margin_mm": float(margin_mm),
                              "all_beams_closing": bool(all_beams_closing)}
    for member in ("beam", "column"):
        if member == "beam":
            closing = bool(all_beams_closing or d_full > 0.0)
        else:
            closing = bool(d_full <= 0.0)
        const = GAP_REGIME_CONSTANTS[member]["closing" if closing else "other"]
        row = {"member": member, "regime": "closing" if closing else "near-zero / opening",
               "m1": float(_predict_gap_bundle(models[member], feature_frame)[0]),
               "knee": const["knee"], "m2": const["m2"], "span_mm": float(case[SPAN[member]])}
        curve = build_gap_curve_points(row)
        row["required_clearance_mm"] = required_clearance_mm(curve, target_drift, margin_mm)
        row["contact_drift_hf_gap"] = contact_drift(curve, HF_GAP_MM)
        result[member] = {"prediction_row": row, "curve": curve}
    result["required_clearance_mm"] = max(result[m]["prediction_row"]["required_clearance_mm"] for m in ("beam", "column"))
    return result


def create_gap_figure(curve_df: pd.DataFrame, prediction_row: Mapping[str, Any]) -> Any:
    member = str(prediction_row.get("member", "beam"))
    color = "#476c9b" if member == "beam" else "#b75d69"
    drift = curve_df["drift_percent"].to_numpy(dtype=float)
    closure = curve_df["closure_mm"].to_numpy(dtype=float)
    knee = float(prediction_row["knee"])
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    ax.plot(drift, closure, color=color, linewidth=2.4, label=f"Predicted closure ({prediction_row['regime']})")
    ax.axvline(knee, color="#6f7378", linestyle="--", linewidth=1.3, label=r"$k^*$")
    ax.axhline(HF_GAP_MM, color="#999999", linestyle=":", linewidth=1.2, label=f"HF-model gap {HF_GAP_MM:.0f} mm")
    ax.set_title(GAP_MEMBER_TITLES.get(member, "Gap model"), fontsize=12, fontweight="bold")
    ax.set_xlabel("Drift [%]")
    ax.set_ylabel("Closure of the interface [mm]")
    ax.grid(True, alpha=0.22, linewidth=0.8)
    ax.legend(frameon=False, loc="upper left")
    ax.set_xlim(float(drift[0]), float(drift[-1]))
    ax.set_ylim(0.0, max(1.15 * float(closure.max()), 1.3 * HF_GAP_MM))
    fig.tight_layout()
    return fig


def build_gap_parameter_export(result: Mapping[str, Any]) -> pd.DataFrame:
    cols = ["member", "regime", "m1", "knee", "m2", "span_mm", "required_clearance_mm", "contact_drift_hf_gap"]
    df = pd.DataFrame([{c: result[m]["prediction_row"][c] for c in cols} for m in ("beam", "column")])
    df["d_full"] = result["d_full"]; df["target_drift"] = result["target_drift"]; df["margin_mm"] = result["margin_mm"]
    return df


def build_gap_curve_export(result: Mapping[str, Any]) -> pd.DataFrame:
    b = result["beam"]["curve"].add_prefix("beam_").rename(columns={"beam_drift_percent": "drift_percent"})
    c = result["column"]["curve"].add_prefix("column_").rename(columns={"column_drift_percent": "drift_percent"})
    return b.merge(c, on="drift_percent", how="inner")
