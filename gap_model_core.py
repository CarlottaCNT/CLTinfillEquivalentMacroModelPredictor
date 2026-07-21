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
    from biella_model_core import sanitize_case_inputs
except ModuleNotFoundError:
    from GUI.biella_model_core import sanitize_case_inputs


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

GAP_DIRECT_MODEL_FILENAMES = {
    "beam": {
        "knee": "CatBoostRegressor_beams_bil_knee_model_bundle.pkl",
        "m1": "CatBoostRegressor_beams_bil_m1_model_bundle.pkl",
        "m2": "CatBoostRegressor_beams_bil_m2_model_bundle.pkl",
    },
    "column": {
        "knee": "CatBoostRegressor_cols_bil_knee_model_bundle.pkl",
        "m1": "CatBoostRegressor_cols_bil_m1_model_bundle.pkl",
        "m2": "CatBoostRegressor_cols_bil_m2_model_bundle.pkl",
    },
}

GAP_MEMBER_DIRS = {
    "beam": GUI_ROOT / "beams" / "bilinear",
    "column": GUI_ROOT / "columns" / "bilinear",
}

GAP_TARGET_DIRS = {
    "knee": "knee_global",
    "m1": "m1_global",
    "m2": "m2_global",
}

GAP_LABELS = {
    "knee": "knee",
    "m1": "m_1",
    "m2": "m_2",
}

GAP_LABELS_HTML = {
    "knee": "knee",
    "m1": "m<sub>1</sub>",
    "m2": "m<sub>2</sub>",
}

GAP_UNITS = {
    "knee": "%",
    "m1": "mm/%",
    "m2": "mm/%",
}

GAP_MEMBER_TITLES = {
    "beam": "Beam gap model",
    "column": "Column gap model",
}


def _candidate_search_roots() -> list[Path]:
    cwd = Path.cwd().resolve()
    roots = [
        LOCAL_MODEL_ROOT,
        GUI_ROOT,
        PROJECT_ROOT,
        cwd,
        cwd / "GUI",
        PROJECT_ROOT / "GUI",
        PROJECT_ROOT / "GAP" / "PLOT" / "predictive_gap_pycaret_qb_compare_nogroups",
        cwd / "GAP" / "PLOT" / "predictive_gap_pycaret_qb_compare_nogroups",
    ]

    unique_roots: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        key = os.path.normcase(str(root))
        if key not in seen:
            seen.add(key)
            unique_roots.append(root)
    return unique_roots


def _find_direct_gap_model_path(member: str, target: str) -> Path | None:
    file_name = GAP_DIRECT_MODEL_FILENAMES[member][target]
    for root in _candidate_search_roots():
        direct_candidate = root / file_name
        if direct_candidate.exists():
            return direct_candidate

        recursive_candidates = sorted(root.rglob(file_name))
        if recursive_candidates:
            return recursive_candidates[0]
    return None


def _read_selected_model_name(folder: Path) -> str | None:
    selected_file = folder / "selected_model.txt"
    if not selected_file.exists():
        return None

    for line in selected_file.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("selected_model"):
            _, value = line.split("=", 1)
            return value.strip()
    return None


def _resolve_gap_model_path(member: str, target: str) -> Path:
    direct_model_path = _find_direct_gap_model_path(member, target)
    if direct_model_path is not None:
        return direct_model_path

    target_dirs: list[Path] = []
    for root in _candidate_search_roots():
        target_dirs.extend(
            [
                root / member / "bilinear" / GAP_TARGET_DIRS[target],
                root / f"{member}s" / "bilinear" / GAP_TARGET_DIRS[target],
            ]
        )

    seen_dirs: set[str] = set()
    for target_dir in target_dirs:
        key = os.path.normcase(str(target_dir))
        if key in seen_dirs:
            continue
        seen_dirs.add(key)

        if not target_dir.exists():
            continue

        selected_model = _read_selected_model_name(target_dir)
        if selected_model:
            selected_dirs = sorted(target_dir.glob(f"model_*_{selected_model}"))
            for model_dir in selected_dirs:
                pkl_files = sorted(model_dir.glob("*.pkl"))
                if pkl_files:
                    return pkl_files[0]

        fallback_files = sorted(target_dir.rglob("*.pkl"))
        if fallback_files:
            return fallback_files[0]

    searched = ", ".join(str(path) for path in _candidate_search_roots())
    raise FileNotFoundError(
        f"Unable to locate the gap-model file for {member}/{target}. Search roots: {searched}"
    )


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
        "rho_b": case["rho_b"] / 100.0,
        "nu": case["eta"] / 100.0,
        "q_over_fcL": float(case["q"]) / (fc_abs * float(case["L"])),
    }
    frame = pd.DataFrame([feature_row], columns=GAP_FEATURE_ORDER)
    frame = frame.replace([np.inf, -np.inf], np.nan)
    if frame.isna().any().any():
        raise ValueError("Non-finite engineered feature for the gap models.")
    return frame


def get_gap_label_html(name: str, include_unit: bool = False) -> str:
    label = GAP_LABELS_HTML.get(name, name)
    unit = GAP_UNITS.get(name, "")
    if include_unit and unit:
        return f"{label} [{unit}]"
    return label


@lru_cache(maxsize=1)
def load_gap_models() -> dict[str, dict[str, Any]]:
    models: dict[str, dict[str, Any]] = {}
    for member in GAP_MEMBER_DIRS:
        models[member] = {}
        for target in GAP_TARGET_DIRS:
            model_path = _resolve_gap_model_path(member, target)
            with model_path.open("rb") as stream:
                models[member][target] = pickle.load(stream)
    return models


def _predict_gap_bundle(bundle: Any, features: pd.DataFrame) -> np.ndarray:
    if isinstance(bundle, dict) and "model" in bundle:
        feature_columns = bundle.get("feature_columns", list(features.columns))
        ordered = features.loc[:, feature_columns]
        model_input: Any = ordered
        if bundle.get("scaler") is not None:
            model_input = bundle["scaler"].transform(ordered)
        return np.asarray(bundle["model"].predict(model_input), dtype=float)
    return np.asarray(bundle.predict(features), dtype=float)


def build_gap_curve_points(
    prediction_row: Mapping[str, Any],
    drift_percent: np.ndarray | None = None,
) -> pd.DataFrame:
    """Reconstruct the bilinear law in normalized and physical units.

    The predictive models return the normalized gap used during training.
    Beam gaps were normalized by the frame span L, while column gaps were
    normalized by the frame height H. Therefore the physical gap is obtained
    by multiplying the normalized response by the corresponding reference
    length in millimetres.
    """
    drift = DEFAULT_DRIFT_PERCENT if drift_percent is None else np.asarray(drift_percent, dtype=float)
    if drift.ndim != 1 or drift.size < 3:
        raise ValueError("drift_percent must be a one-dimensional array with at least three values.")

    drift = np.asarray(drift, dtype=float)
    knee = float(np.clip(float(prediction_row["knee"]), float(drift[1]), float(drift[-2])))
    m1_normalized = float(prediction_row["m1"])
    m2_normalized = float(prediction_row["m2"])
    reference_length_mm = float(prediction_row["reference_length_mm"])

    hinge = np.maximum(0.0, drift - knee)
    gap_normalized = m1_normalized * drift + (m2_normalized - m1_normalized) * hinge
    gap_mm = gap_normalized * reference_length_mm

    return pd.DataFrame(
        {
            "drift_percent": drift,
            "gap_response_normalized": gap_normalized,
            "gap_response_mm": gap_mm,
        }
    )

def predict_gap_parameters(values: Mapping[str, Any]) -> dict[str, Any]:
    feature_frame = _build_gap_feature_frame(values)
    models = load_gap_models()
    case = sanitize_case_inputs(values)

    result: dict[str, Any] = {"features": feature_frame.copy()}
    for member in ("beam", "column"):
        reference_length_name = "L" if member == "beam" else "H"
        reference_length_mm = float(case[reference_length_name])
        m1_normalized = float(_predict_gap_bundle(models[member]["m1"], feature_frame)[0])
        m2_normalized = float(_predict_gap_bundle(models[member]["m2"], feature_frame)[0])

        prediction_row = {
            "member": member,
            "knee": float(_predict_gap_bundle(models[member]["knee"], feature_frame)[0]),
            # Original model outputs, retained for compatibility and auditing.
            "m1": m1_normalized,
            "m2": m2_normalized,
            "m1_normalized_per_percent": m1_normalized,
            "m2_normalized_per_percent": m2_normalized,
            # Physical outputs used by the GUI.
            "m1_mm_per_percent": m1_normalized * reference_length_mm,
            "m2_mm_per_percent": m2_normalized * reference_length_mm,
            "reference_length_mm": reference_length_mm,
            "reference_length_name": reference_length_name,
        }
        result[member] = {
            "prediction_row": prediction_row,
            "curve": build_gap_curve_points(prediction_row),
        }

    return result

def create_gap_figure(curve_df: pd.DataFrame, prediction_row: Mapping[str, Any]) -> Any:
    member = str(prediction_row.get("member", "beam"))
    title = GAP_MEMBER_TITLES.get(member, "Gap model")
    color = "#476c9b" if member == "beam" else "#b75d69"

    drift = curve_df["drift_percent"].to_numpy(dtype=float)
    response_mm = curve_df["gap_response_mm"].to_numpy(dtype=float)
    knee = float(np.clip(float(prediction_row["knee"]), float(drift[1]), float(drift[-2])))
    knee_value_mm = float(prediction_row["m1_mm_per_percent"]) * knee
    reference_name = str(prediction_row["reference_length_name"])
    reference_length_mm = float(prediction_row["reference_length_mm"])

    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    ax.plot(drift, response_mm, color=color, linewidth=2.4, label="Predicted bilinear law")
    ax.axvline(knee, color="#6f7378", linestyle="--", linewidth=1.3, label="knee")
    ax.scatter([knee], [knee_value_mm], color=color, edgecolor="white", linewidth=0.9, s=55, zorder=5)

    ax.set_title(f"{title}  |  reference: {reference_name} = {reference_length_mm:.0f} mm", fontsize=11, fontweight="bold")
    ax.set_xlabel("Drift [%]")
    ax.set_ylabel("Gap [mm]")
    ax.grid(True, alpha=0.22, linewidth=0.8)
    ax.legend(frameon=False, loc="best")
    ax.set_xlim(float(drift[0]), float(drift[-1]))

    response_span = float(np.max(response_mm) - np.min(response_mm))
    margin = 0.08 * response_span if response_span > 1e-9 else 0.5
    ax.set_ylim(float(np.min(response_mm) - margin), float(np.max(response_mm) + margin))
    fig.tight_layout()
    return fig

def build_gap_parameter_export(result: Mapping[str, Any]) -> pd.DataFrame:
    rows = []
    for member in ("beam", "column"):
        row = result[member]["prediction_row"]
        rows.append(
            {
                "member": member,
                "knee_percent": float(row["knee"]),
                "m1_normalized_per_percent": float(row["m1_normalized_per_percent"]),
                "m2_normalized_per_percent": float(row["m2_normalized_per_percent"]),
                "m1_mm_per_percent": float(row["m1_mm_per_percent"]),
                "m2_mm_per_percent": float(row["m2_mm_per_percent"]),
                "reference_length_name": str(row["reference_length_name"]),
                "reference_length_mm": float(row["reference_length_mm"]),
            }
        )
    return pd.DataFrame(rows)


def build_gap_curve_export(result: Mapping[str, Any]) -> pd.DataFrame:
    beam_curve = result["beam"]["curve"].rename(
        columns={
            "gap_response_normalized": "beam_gap_normalized",
            "gap_response_mm": "beam_gap_mm",
        }
    )
    column_curve = result["column"]["curve"].rename(
        columns={
            "gap_response_normalized": "column_gap_normalized",
            "gap_response_mm": "column_gap_mm",
        }
    )
    return beam_curve.merge(column_curve, on="drift_percent", how="inner")
