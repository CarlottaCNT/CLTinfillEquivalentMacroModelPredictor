from __future__ import annotations

from functools import lru_cache
import importlib.util
import pickle
from pathlib import Path
import sys
from typing import Any, Mapping

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, Rectangle
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYCARET_ROOT = PROJECT_ROOT / "PyCaret_Regression_Evaluation"
GUI_ROOT = Path(__file__).resolve().parent
LOCAL_MODEL_ROOT = GUI_ROOT / "models"
L0 = 1000.0
F_SCREW_EQ = 235.6


def _first_existing_path(*candidates: Path) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]

DEFAULT_MODEL_PATHS = {
    "alpha_cluster0": LOCAL_MODEL_ROOT / "CatBoost_alpha_0_model_bundle.pkl",
    "alpha_cluster1": LOCAL_MODEL_ROOT / "CatBoost_alpha_1_model_bundle.pkl",
    # E0 and sigma_eps0: CatBoost refitted without early stopping on the test set (same hyperparameters).
    "E_0": LOCAL_MODEL_ROOT / "E0_norm_no_es_bundle.pkl",
    "sigma_eps0": LOCAL_MODEL_ROOT / "sigma_eps0_norm_no_es_bundle.pkl",
}

FEATURE_COLUMNS = [
    "L",
    "H",
    "Bc",
    "Hc",
    "Bb",
    "Hb",
    "fc",
    "fy",
    "rho_c",
    "rho_t",
    "rho_b",
    "eta",
    "q",
    "t_CLT",
    "s_sb",
    "s_sc",
]

PARAMETER_SPECS: dict[str, dict[str, Any]] = {
    "L": {
        "label": "L",
        "description": "Bay length between column axes [mm]",
        "min": 4000.0,
        "max": 6000.0,
        "default": 5000.0,
        "step": 50.0,
        "format": "%.0f",
    },
    "H": {
        "label": "H",
        "description": "Storey height between beam axes [mm]",
        "min": 3000.0,
        "max": 4200.0,
        "default": 3600.0,
        "step": 50.0,
        "format": "%.0f",
    },
    "Bc": {
        "label": "Bc",
        "description": "Column width [mm]",
        "min": 300.0,
        "max": 700.0,
        "default": 400.0,
        "step": 10.0,
        "format": "%.0f",
    },
    "Hc": {
        "label": "Hc",
        "description": "Column depth [mm]",
        "min": 300.0,
        "max": 700.0,
        "default": 500.0,
        "step": 10.0,
        "format": "%.0f",
    },
    "Bb": {
        "label": "Bb",
        "description": "Beam width [mm]",
        "min": 150.0,
        "max": 700.0,
        "default": 300.0,
        "step": 10.0,
        "format": "%.0f",
    },
    "Hb": {
        "label": "Hb",
        "description": "Beam depth [mm]",
        "min": 250.0,
        "max": 800.0,
        "default": 500.0,
        "step": 10.0,
        "format": "%.0f",
    },
    "fc": {
        "label": "fc",
        "description": "Concrete compressive strength [MPa]",
        "min": 20.0,
        "max": 45.0,
        "default": 35.0,
        "step": 1.0,
        "format": "%.0f",
    },
    "fy": {
        "label": "fy",
        "description": "Steel yield strength [MPa]",
        "min": 350.0,
        "max": 550.0,
        "default": 450.0,
        "step": 5.0,
        "format": "%.0f",
    },
    "rho_c": {
        "label": "rho_c",
        "description": "Column reinforcement ratio [%]",
        "min": 0.5,
        "max": 4.0,
        "default": 2.5,
        "step": 0.1,
        "format": "%.1f",
    },
    "rho_t": {
        "label": "rho_t",
        "description": "Top beam reinforcement ratio [%]",
        "min": 1.0,
        "max": 4.0,
        "default": 2.0,
        "step": 0.1,
        "format": "%.1f",
    },
    "rho_b": {
        "label": "rho_b",
        "description": "Bottom beam reinforcement ratio [%] (between rho_t/3 and rho_t)",
        "min": 0.33,
        "max": 4.0,
        "default": 1.5,
        "step": 0.1,
        "format": "%.1f",
    },
    "eta": {
        "label": "eta",
        "description": "Axial load ratio [%]",
        "min": 5.0,
        "max": 20.0,
        "default": 12.0,
        "step": 0.5,
        "format": "%.1f",
    },
    "q": {
        "label": "q",
        "description": "Distributed load [kN/m]",
        "min": 25.0,
        "max": 50.0,
        "default": 40.0,
        "step": 1.0,
        "format": "%.0f",
    },
    "t_CLT": {
        "label": "t_CLT",
        "description": "CLT thickness [mm]",
        "min": 60.0,
        "max": 150.0,
        "default": 100.0,
        "step": 5.0,
        "format": "%.0f",
    },
    "s_sb": {
        "label": "s_sb",
        "description": "Beam screw spacing L/n_sb [mm] (n_sb = 25-50)",
        "min": 80.0,
        "max": 240.0,
        "default": 160.0,
        "step": 1.0,
        "format": "%.0f",
    },
    "s_sc": {
        "label": "s_sc",
        "description": "Column screw spacing H/n_sc [mm] (n_sc = 20-50)",
        "min": 60.0,
        "max": 210.0,
        "default": 120.0,
        "step": 1.0,
        "format": "%.0f",
    },
}

PARAMETER_GROUPS = {
    "Geometry": ["L", "H", "Bc", "Hc", "Bb", "Hb", "t_CLT"],
    "Materials": ["fc", "fy", "rho_c", "rho_t", "rho_b", "eta", "q"],
    "Connections": ["s_sb", "s_sc"],
}

DISPLAY_LABELS = {
    "L": "L",
    "H": "H",
    "Bc": "B_c",
    "Hc": "H_c",
    "Bb": "B_b",
    "Hb": "H_b",
    "fc": "f_c",
    "fy": "f_y",
    "rho_c": "rho_c",
    "rho_t": "rho_t",
    "rho_b": "rho_b",
    "eta": "eta",
    "q": "q",
    "t_CLT": "t_CLT",
    "s_sb": "s_sb",
    "s_sc": "s_sc",
    "n_sb": "n_sb",
    "n_sc": "n_sc",
    "N_tot": "N_tot",
    "E_0": "E_0",
    "sigma_eps0": "sigma_eps0",
    "alpha": "alpha",
    "alpha_cluster": "Selected cluster",
    "alpha_cluster0": "alpha cluster 0",
    "alpha_cluster1": "alpha cluster 1",
    "alpha_lda_score": "LDA score",
}

DISPLAY_LABELS_HTML = {
    "L": "L",
    "H": "H",
    "Bc": "B<sub>c</sub>",
    "Hc": "H<sub>c</sub>",
    "Bb": "B<sub>b</sub>",
    "Hb": "H<sub>b</sub>",
    "fc": "f<sub>c</sub>",
    "fy": "f<sub>y</sub>",
    "rho_c": "&rho;<sub>c</sub>",
    "rho_t": "&rho;<sub>t</sub>",
    "rho_b": "&rho;<sub>b</sub>",
    "eta": "&eta;",
    "q": "q",
    "t_CLT": "t<sub>CLT</sub>",
    "s_sb": "s<sub>sb</sub>",
    "s_sc": "s<sub>sc</sub>",
    "n_sb": "n<sub>sb</sub>",
    "n_sc": "n<sub>sc</sub>",
    "N_tot": "N<sub>tot</sub>",
    "E_0": "E<sub>0</sub>",
    "sigma_eps0": "&sigma;<sub>eps0</sub>",
    "alpha": "&alpha;",
    "alpha_cluster": "Selected cluster",
    "alpha_cluster0": "&alpha; cluster 0",
    "alpha_cluster1": "&alpha; cluster 1",
    "alpha_lda_score": "LDA score",
}

DISPLAY_LABELS_MATH = {
    "L": r"$L$",
    "H": r"$H$",
    "Bc": r"$B_c$",
    "Hc": r"$H_c$",
    "Bb": r"$B_b$",
    "Hb": r"$H_b$",
    "fc": r"$f_c$",
    "fy": r"$f_y$",
    "rho_c": r"$\rho_c$",
    "rho_t": r"$\rho_t$",
    "rho_b": r"$\rho_b$",
    "eta": r"$\eta$",
    "q": r"$q$",
    "t_CLT": r"$t_{CLT}$",
    "s_sb": r"$s_{sb}$",
    "s_sc": r"$s_{sc}$",
    "n_sb": r"$n_{sb}$",
    "n_sc": r"$n_{sc}$",
    "N_tot": r"$N_{tot}$",
    "E_0": r"$E_0$",
    "sigma_eps0": r"$\sigma_{eps0}$",
    "alpha": r"$\alpha$",
    "alpha_cluster": "Selected cluster",
    "alpha_cluster0": r"$\alpha$ cluster 0",
    "alpha_cluster1": r"$\alpha$ cluster 1",
    "alpha_lda_score": "LDA score",
}

DISPLAY_UNITS = {
    "L": "mm",
    "H": "mm",
    "Bc": "mm",
    "Hc": "mm",
    "Bb": "mm",
    "Hb": "mm",
    "fc": "MPa",
    "fy": "MPa",
    "rho_c": "%",
    "rho_t": "%",
    "rho_b": "%",
    "eta": "%",
    "q": "kN/m",
    "t_CLT": "mm",
    "s_sb": "mm",
    "s_sc": "mm",
    "N_tot": "-",
    "E_0": "-",
    "sigma_eps0": "-",
    "alpha": "-",
}

MODEL_FEATURE_COLUMNS = [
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

# Full 16-variable discriminant (supplementary material). Used to route the gap regimes.
LDA_FULL_COEFFICIENTS = {
    "L_over_L0": -1.455141,
    "L_over_H": -3.827134,
    "Hc_over_H": -59.155477,
    "Hb_over_L": 54.533341,
    "Bc_over_Hb": 0.322572,
    "Bb_over_Bc": 1.214646,
    "tCLT_over_Hc": -3.843777,
    "rho_sb": 1547.783750,
    "rho_sc": -1038.937359,
    "fc_over_fscrew_eq": -3.479860,
    "fy_over_fc": -0.070674,
    "rho_c": -45.215574,
    "rho_t": 33.766134,
    "rho_b": 5.513154,
    "nu": 6.210410,
    "q_over_fcL": 476.188648,
}

LDA_FULL_INTERCEPT = 11.972579

# Reduced 5-variable discriminant printed in the paper (Eq. LDA_law_top5_refit). Selects the alpha regime:
# d > 0 -> alpha_1 (milder softening), d <= 0 -> alpha_0 (steeper softening).
LDA_COEFFICIENTS = {
    "rho_sb": 1480.961120,
    "rho_sc": -1009.667436,
    "Hc_over_H": -50.034537,
    "L_over_H": -3.888483,
    "L_over_L0": -1.461514,
}

LDA_INTERCEPT = 15.224554

LABELS = DISPLAY_LABELS

VALUE_SCALE = {}


def default_feature_values() -> dict[str, float]:
    return {name: float(spec["default"]) for name, spec in PARAMETER_SPECS.items()}


def ensure_pandas_available() -> None:
    if hasattr(pd, "DataFrame"):
        return

    source = getattr(pd, "__file__", None) or "namespace package"
    raise RuntimeError(
        "pandas is not fully available in the current Python environment. "
        f"Current import source: {source}. Install a complete pandas build in the "
        "same environment used to run Streamlit."
    )


def sanitize_case_inputs(values: Mapping[str, Any]) -> dict[str, float]:
    sanitized: dict[str, float] = {}
    for name, spec in PARAMETER_SPECS.items():
        value = float(values.get(name, spec["default"]))
        value = max(float(spec["min"]), min(float(spec["max"]), value))
        sanitized[name] = value

    sanitized["fc"] = abs(sanitized["fc"])
    sanitized["rho_t"] = max(sanitized["rho_t"], 1e-6)
    sanitized["rho_b"] = max(sanitized["rho_b"], 1e-6)
    sanitized["s_sb"] = max(sanitized["s_sb"], 1.0)
    sanitized["s_sc"] = max(sanitized["s_sc"], 1.0)
    return sanitized


def compute_case_derived_values(values: Mapping[str, Any]) -> dict[str, float]:
    case = sanitize_case_inputs(values)
    n_sb = max(1, int(round(case["L"] / case["s_sb"])))
    n_sc = max(1, int(round(case["H"] / case["s_sc"])))
    axial_load = case["Bc"] * case["Hc"] * case["fc"] * (case["eta"] / 100.0) / 1000.0

    return {
        "n_sb": n_sb,
        "n_sc": n_sc,
        "N_tot": n_sb + n_sc,
        "BbFactor": case["Bb"] / case["Bc"],
        "HbFactor": case["L"] / case["Hb"],
        "CLT_thick": case["t_CLT"],
        "ni": case["eta"] / 100.0,
        "EleLoad": case["q"],
        "rho_col": case["rho_c"] / 100.0,
        "rho_beamtop": case["rho_t"] / 100.0,
        "rho_beambotFactor": case["rho_b"] / case["rho_t"],
        "Fy": case["fy"],
        "n_screw_beam": n_sb,
        "n_screw_col": n_sc,
        "N": axial_load,
    }


def build_feature_frame(values: Mapping[str, Any]) -> pd.DataFrame:
    ensure_pandas_available()
    case = sanitize_case_inputs(values)
    return pd.DataFrame([{column: case[column] for column in FEATURE_COLUMNS}])


def concrete_modulus_ec(fc_abs: float) -> float:
    return 22000.0 * (fc_abs / 10.0) ** 0.3


def build_model_feature_frame(values: Mapping[str, Any] | pd.DataFrame) -> pd.DataFrame:
    ensure_pandas_available()
    if isinstance(values, pd.DataFrame):
        raw = values.copy()
    else:
        raw = build_feature_frame(values)

    rows: list[dict[str, float]] = []
    for _, row in raw.iterrows():
        case = sanitize_case_inputs(row)
        derived = compute_case_derived_values(case)
        fc_abs = abs(float(case["fc"]))
        if fc_abs == 0.0:
            raise ValueError("fc must be nonzero.")

        rho_t = float(case["rho_t"]) / 100.0
        # Training feature "rho_b" = rho_beamtop / rho_beambotFactor = rho_t^2 / rho_b (physical ratios).
        rho_b = (float(case["rho_t"]) / 100.0) ** 2 / (float(case["rho_b"]) / 100.0)
        rho_c = float(case["rho_c"]) / 100.0
        nu = float(case["eta"]) / 100.0

        rows.append(
            {
                "L_over_L0": float(case["L"]) / L0,
                "L_over_H": float(case["L"]) / float(case["H"]),
                "Hc_over_H": float(case["Hc"]) / float(case["H"]),
                "Hb_over_L": float(case["Hb"]) / float(case["L"]),
                "Bc_over_Hb": float(case["Bc"]) / float(case["Hb"]),
                "Bb_over_Bc": float(case["Bb"]) / float(case["Bc"]),
                "tCLT_over_Hc": float(case["t_CLT"]) / float(case["Hc"]),
                "rho_sb": float(derived["n_sb"]) / float(case["L"]),
                "rho_sc": float(derived["n_sc"]) / float(case["H"]),
                "fc_over_fscrew_eq": fc_abs / F_SCREW_EQ,
                "fy_over_fc": float(case["fy"]) / fc_abs,
                "rho_c": rho_c,
                "rho_t": rho_t,
                "rho_b": rho_b,
                "nu": nu,
                "q_over_fcL": float(case["q"]) / (fc_abs * float(case["L"])),
            }
        )

    features = pd.DataFrame(rows, index=raw.index)
    features = features.replace([np.inf, -np.inf], np.nan)
    if features[MODEL_FEATURE_COLUMNS].isna().any().any():
        raise ValueError("Non-finite engineered feature for the CatBoost models.")
    return features[MODEL_FEATURE_COLUMNS]


# Range of the 16 dimensionless features in the training dataset (5,077 configurations).
DATASET_FEATURE_RANGES = {
    "L_over_L0": (4, 6),
    "L_over_H": (0.9523809524, 2),
    "Hc_over_H": (0.07142857143, 0.2333333333),
    "Hb_over_L": (0.06666666667, 0.1),
    "Bc_over_Hb": (0.5, 2.56097561),
    "Bb_over_Bc": (0.5, 1),
    "tCLT_over_Hc": (0.08571428571, 0.5),
    "rho_sb": (0.004166666667, 0.0125),
    "rho_sc": (0.004761904762, 0.01666666667),
    "fc_over_fscrew_eq": (0.08489494907, 0.1909963922),
    "fy_over_fc": (7.889234564, 27.00861481),
    "rho_c": (0.00500175, 0.03999825),
    "rho_t": (0.0100015, 0.0399985),
    "rho_b": (0.01022766629, 0.1160295417),
    "nu": (0.0500075, 0.1999925),
    "q_over_fcL": (9.592937668e-05, 0.0005940414675),
}


def domain_warnings(values: Mapping[str, Any]) -> list[str]:
    """Features outside the range of the training dataset (predictions there are extrapolations)."""
    row = build_model_feature_frame(values).iloc[0]
    out = []
    for name, (lo, hi) in DATASET_FEATURE_RANGES.items():
        v = float(row[name])
        if v < lo * (1 - 1e-6) or v > hi * (1 + 1e-6):
            out.append(f"{name} = {v:.4g} outside the dataset range [{lo:.4g}, {hi:.4g}]")
    return out


def compute_lda_score(row: Mapping[str, Any]) -> float:
    """Reduced discriminant d_reduced (alpha regime)."""
    score = LDA_INTERCEPT
    for column, coefficient in LDA_COEFFICIENTS.items():
        score += coefficient * float(row[column])
    return float(score)


def compute_full_lda_score(row: Mapping[str, Any]) -> float:
    """Full discriminant d_full (gap regime routing)."""
    score = LDA_FULL_INTERCEPT
    for column, coefficient in LDA_FULL_COEFFICIENTS.items():
        score += coefficient * float(row[column])
    return float(score)


def build_project_grid(
    base_case: Mapping[str, Any],
    n_sb_values: list[int],
    n_sc_values: list[int],
) -> pd.DataFrame:
    ensure_pandas_available()
    case = sanitize_case_inputs(base_case)
    rows = []
    for n_sb in sorted(set(int(value) for value in n_sb_values if int(value) > 0)):
        for n_sc in sorted(set(int(value) for value in n_sc_values if int(value) > 0)):
            row = dict(case)
            row["s_sb"] = case["L"] / float(n_sb)
            row["s_sc"] = case["H"] / float(n_sc)
            rows.append(row)

    if not rows:
        raise ValueError("The project grid is empty. Choose at least one n_sb and one n_sc value.")

    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def ensure_project_root_on_path() -> None:
    project_root = str(PROJECT_ROOT)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)


@lru_cache(maxsize=None)
def _load_helper_module(module_name: str, module_path: str) -> Any:
    ensure_project_root_on_path()
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to create import spec for {module_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=None)
def load_ml_models() -> dict[str, Any]:
    models = {}
    for name, path in DEFAULT_MODEL_PATHS.items():
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        with path.open("rb") as stream:
            models[name] = pickle.load(stream)
    return models


def _predict_bundle(bundle: Any, features: pd.DataFrame) -> np.ndarray:
    if isinstance(bundle, dict) and "model" in bundle:
        feature_columns = bundle.get("feature_columns", list(features.columns))
        ordered = features.loc[:, feature_columns]
        model_input: Any = ordered
        if bundle.get("scaler") is not None:
            model_input = bundle["scaler"].transform(ordered)
        return np.asarray(bundle["model"].predict(model_input), dtype=float)
    return np.asarray(bundle.predict(features), dtype=float)


def predict_biella_parameters(values: Mapping[str, Any]) -> dict[str, Any]:
    ensure_pandas_available()
    models = load_ml_models()
    features = build_feature_frame(values)
    model_features = build_model_feature_frame(features)
    case = sanitize_case_inputs(values)
    derived = compute_case_derived_values(case)
    fc_abs = abs(float(case["fc"]))
    ec = concrete_modulus_ec(fc_abs)

    alpha_cluster0 = float(_predict_bundle(models["alpha_cluster0"], model_features)[0])
    alpha_cluster1 = float(_predict_bundle(models["alpha_cluster1"], model_features)[0])
    e0_norm = float(_predict_bundle(models["E_0"], model_features)[0])
    sigma_eps0_norm = float(_predict_bundle(models["sigma_eps0"], model_features)[0])
    e_0 = e0_norm * ec
    sigma_eps0 = sigma_eps0_norm * fc_abs

    lda_score = compute_lda_score(model_features.iloc[0])
    alpha_cluster = int(1 if lda_score > 0.0 else 0)
    alpha = alpha_cluster1 if alpha_cluster == 1 else alpha_cluster0

    prediction_row = {
        **case,
        **derived,
        "alpha_cluster0": alpha_cluster0,
        "alpha_cluster1": alpha_cluster1,
        "E0_norm": e0_norm,
        "sigma_eps0_norm": sigma_eps0_norm,
        "Ec": ec,
        "E_0": e_0,
        "sigma_eps0": sigma_eps0,
        "alpha_lda_score": lda_score,
        "alpha_cluster": alpha_cluster,
        "alpha": alpha,
    }

    summary_table = pd.DataFrame(
        [
            ("alpha cluster 0", alpha_cluster0),
            ("alpha cluster 1", alpha_cluster1),
            ("LDA score", lda_score),
            ("selected cluster", alpha_cluster),
            ("alpha", alpha),
            ("E_0", e_0),
            ("sigma_eps0", sigma_eps0),
        ],
        columns=["Parameter", "Value"],
    )

    return {
        "features": features,
        "prediction_row": prediction_row,
        "summary_table": summary_table,
    }


def predict_biella_grid(df: pd.DataFrame) -> pd.DataFrame:
    ensure_pandas_available()
    models = load_ml_models()
    missing_columns = [column for column in FEATURE_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing feature columns for prediction: {missing_columns}")

    prediction_df = df.copy()
    x = prediction_df[FEATURE_COLUMNS]
    model_x = build_model_feature_frame(x)

    prediction_df["alpha_cluster0"] = _predict_bundle(models["alpha_cluster0"], model_x)
    prediction_df["alpha_cluster1"] = _predict_bundle(models["alpha_cluster1"], model_x)
    prediction_df["E0_norm"] = _predict_bundle(models["E_0"], model_x)
    prediction_df["sigma_eps0_norm"] = _predict_bundle(models["sigma_eps0"], model_x)

    fc_abs = prediction_df["fc"].abs().astype(float)
    ec = concrete_modulus_ec(fc_abs)
    prediction_df["Ec"] = ec
    prediction_df["E_0"] = prediction_df["E0_norm"] * ec
    prediction_df["sigma_eps0"] = prediction_df["sigma_eps0_norm"] * fc_abs

    lda_score = np.full(len(prediction_df), LDA_INTERCEPT, dtype=float)
    for column, coefficient in LDA_COEFFICIENTS.items():
        lda_score += coefficient * model_x[column].astype(float).to_numpy()

    prediction_df["alpha_lda_score"] = lda_score
    prediction_df["alpha_cluster"] = np.where(prediction_df["alpha_lda_score"] > 0.0, 1, 0)
    prediction_df["alpha"] = np.where(
        prediction_df["alpha_cluster"] == 1,
        prediction_df["alpha_cluster1"],
        prediction_df["alpha_cluster0"],
    )

    prediction_df["n_sb"] = np.maximum(1, np.rint(prediction_df["L"] / prediction_df["s_sb"]).astype(int))
    prediction_df["n_sc"] = np.maximum(1, np.rint(prediction_df["H"] / prediction_df["s_sc"]).astype(int))
    prediction_df["N_tot"] = prediction_df["n_sb"] + prediction_df["n_sc"]
    return prediction_df


def build_constitutive_law_points(prediction_row: Mapping[str, Any]) -> pd.DataFrame:
    ensure_pandas_available()
    stiffness = float(prediction_row["E_0"])
    sigma_eps0 = float(prediction_row["sigma_eps0"])
    alpha = float(prediction_row["alpha"])

    if stiffness == 0.0:
        raise ValueError("E_0 is zero, so the constitutive law cannot be built.")
    if alpha == 0.0:
        raise ValueError("alpha is zero, so the constitutive law cannot be built.")

    uy = sigma_eps0 / stiffness
    umax = uy + ((-sigma_eps0) / (stiffness * alpha))
    uu = umax * 3.0

    return pd.DataFrame(
        {
            "Displacement": [0.0, uy, umax, uu],
            "Force": [0.0, sigma_eps0, 0.0, 0.0],
            "Point": ["origin", "peak", "softening", "tail"],
        }
    )


def create_constitutive_law_figure(curve_df: pd.DataFrame) -> Any:
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.plot(curve_df["Displacement"], curve_df["Force"], color="darkred", linewidth=2.0)
    ax.scatter(curve_df["Displacement"], curve_df["Force"], color="darkslategray", zorder=3)

    for _, row in curve_df.iterrows():
        ax.annotate(
            row["Point"],
            (row["Displacement"], row["Force"]),
            textcoords="offset points",
            xytext=(6, 8),
            fontsize=9,
        )

    ax.set_xlabel("Equivalent deformation")
    ax.set_ylabel("Equivalent stress")
    ax.set_title("Equivalent Macro-model Constitutive Law")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.7)
    fig.tight_layout()
    return fig


def create_geometry_figure(values: Mapping[str, Any]) -> Any:
    case = sanitize_case_inputs(values)
    derived = compute_case_derived_values(case)

    length = case["L"]
    height = case["H"]
    column_depth = case["Hc"]
    beam_depth = case["Hb"]
    outer_width = length + 2.0 * column_depth
    outer_height = height + 2.0 * beam_depth

    fig, ax = plt.subplots(figsize=(8.0, 5.8))
    ax.set_aspect("equal")

    panel_x = column_depth
    panel_y = beam_depth

    beam_color = "#d9d9d9"
    panel_color = "#ead6ae"

    ax.add_patch(Rectangle((0, 0), outer_width, beam_depth, facecolor=beam_color, edgecolor="#b0b0b0"))
    ax.add_patch(
        Rectangle((0, beam_depth + height), outer_width, beam_depth, facecolor=beam_color, edgecolor="#b0b0b0")
    )
    ax.add_patch(Rectangle((0, 0), column_depth, outer_height, facecolor=beam_color, edgecolor="#b0b0b0"))
    ax.add_patch(
        Rectangle((column_depth + length, 0), column_depth, outer_height, facecolor=beam_color, edgecolor="#b0b0b0")
    )
    ax.add_patch(Rectangle((panel_x, panel_y), length, height, facecolor=panel_color, edgecolor="#8e8e8e", lw=1.5))

    beam_screw_spacing = length / (derived["n_sb"] + 1)
    for index in range(1, derived["n_sb"] + 1):
        screw_x = panel_x + index * beam_screw_spacing
        ax.plot(screw_x, panel_y, marker="o", color="#2b6ca3", markersize=2.8)
        ax.plot(screw_x, panel_y + height, marker="o", color="#2b6ca3", markersize=2.8)

    col_screw_spacing = height / (derived["n_sc"] + 1)
    for index in range(1, derived["n_sc"] + 1):
        screw_y = panel_y + index * col_screw_spacing
        ax.plot(panel_x, screw_y, marker="o", color="#2b6ca3", markersize=2.8)
        ax.plot(panel_x + length, screw_y, marker="o", color="#2b6ca3", markersize=2.8)

    def draw_dimension(
        start: tuple[float, float],
        end: tuple[float, float],
        text: str,
        text_position: tuple[float, float],
        rotation: float = 0.0,
    ) -> None:
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={"arrowstyle": "<->", "color": "gray", "lw": 1.5},
            zorder=7,
            annotation_clip=False,
        )
        ax.text(
            text_position[0],
            text_position[1],
            text,
            fontsize=10,
            color="dimgray",
            ha="center",
            va="center",
            rotation=rotation,
            zorder=8,
        )

    top_beam_top_y = outer_height
    axial_arrow_y0 = top_beam_top_y + 0.08 * outer_height
    axial_arrow_y1 = top_beam_top_y + 0.01 * outer_height
    for arrow_x in (column_depth / 2.0, column_depth + length + column_depth / 2.0):
        ax.annotate(
            "",
            xy=(arrow_x, axial_arrow_y1),
            xytext=(arrow_x, axial_arrow_y0),
            arrowprops={"arrowstyle": "-|>", "lw": 2.4, "color": "firebrick"},
            zorder=6,
            annotation_clip=False,
        )
        ax.text(
            arrow_x,
            outer_height + 0.10 * outer_height,
            rf"$N_{{col}}$ = {derived['N']:.1f} kN",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="firebrick",
            zorder=7,
        )

    distributed_arrows = max(4, min(18, int(length / 250.0)))
    distributed_arrow_y0 = top_beam_top_y + 0.07 * outer_height
    distributed_arrow_y1 = top_beam_top_y + 0.005 * outer_height
    for index in range(distributed_arrows):
        arrow_x = panel_x + (index + 0.5) * length / distributed_arrows
        ax.annotate(
            "",
            xy=(arrow_x, distributed_arrow_y1),
            xytext=(arrow_x, distributed_arrow_y0),
            arrowprops={"arrowstyle": "-|>", "lw": 1.8, "color": "darkslategray"},
            zorder=6,
            annotation_clip=False,
        )
    ax.text(
        panel_x + length / 2.0,
        outer_height + 0.14 * outer_height,
        rf"$q$ = {case['q']:.1f} kN/m",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
        color="darkslategray",
        zorder=7,
    )

    dimension_y = -0.08 * outer_height
    draw_dimension(
        (panel_x, dimension_y),
        (panel_x + length, dimension_y),
        rf"$L$ = {length:.0f} mm",
        (panel_x + length / 2.0, -0.13 * outer_height),
    )
    draw_dimension(
        (outer_width + 0.06 * outer_width, panel_y),
        (outer_width + 0.06 * outer_width, panel_y + height),
        rf"$H$ = {height:.0f} mm",
        (outer_width + 0.11 * outer_width, panel_y + height / 2.0),
        rotation=90.0,
    )
    draw_dimension(
        (0.0, -0.02 * outer_height),
        (column_depth, -0.02 * outer_height),
        rf"$H_c$ = {column_depth:.0f} mm",
        (column_depth / 2.0, -0.06 * outer_height),
    )
    draw_dimension(
        (outer_width + 0.17 * outer_width, 0.0),
        (outer_width + 0.17 * outer_width, beam_depth),
        rf"$H_b$ = {beam_depth:.0f} mm",
        (outer_width + 0.23 * outer_width, beam_depth / 2.0),
        rotation=90.0,
    )

    panel_box = {"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#c4b28b", "alpha": 0.9}
    ax.text(
        panel_x + 0.50 * length,
        panel_y + 0.10 * height,
        rf"$n_{{sb}}$ = {derived['n_sb']}" + "\n" + rf"$s_{{sb}}$ = {case['s_sb']:.1f} mm",
        ha="center",
        va="center",
        fontsize=10,
        color="black",
        bbox=panel_box,
        zorder=8,
    )
    ax.text(
        panel_x + 0.83 * length,
        panel_y + 0.56 * height,
        rf"$n_{{sc}}$ = {derived['n_sc']}" + "\n" + rf"$s_{{sc}}$ = {case['s_sc']:.1f} mm",
        ha="center",
        va="center",
        fontsize=10,
        color="black",
        bbox=panel_box,
        zorder=8,
    )

    ax.set_xlim(-0.06 * outer_width, outer_width + 0.26 * outer_width)
    ax.set_ylim(-0.22 * outer_height, outer_height + 0.22 * outer_height)
    ax.axis("off")
    fig.tight_layout()
    return fig


def _equivalent_bar_diameter(bar_area: float) -> float:
    if bar_area <= 0.0:
        return 0.0
    return float(np.sqrt((4.0 * bar_area) / np.pi))


def _draw_section_dimensions(
    ax: Any,
    width: float,
    height: float,
    width_label: str,
    height_label: str,
) -> None:
    ax.annotate(
        "",
        xy=(0.0, -0.12 * height),
        xytext=(width, -0.12 * height),
        arrowprops={"arrowstyle": "<->", "color": "gray", "lw": 1.3},
        annotation_clip=False,
    )
    ax.text(width / 2.0, -0.19 * height, width_label, ha="center", va="center", fontsize=10, color="dimgray")
    ax.annotate(
        "",
        xy=(1.10 * width, 0.0),
        xytext=(1.10 * width, height),
        arrowprops={"arrowstyle": "<->", "color": "gray", "lw": 1.3},
        annotation_clip=False,
    )
    ax.text(
        1.18 * width,
        height / 2.0,
        height_label,
        ha="center",
        va="center",
        rotation=90.0,
        fontsize=10,
        color="dimgray",
    )


def create_section_figure(values: Mapping[str, Any], member: str) -> Any:
    case = sanitize_case_inputs(values)
    cover = min(30.0, 0.12 * min(case["Bc"], case["Hc"], case["Bb"], case["Hb"]))

    if member == "column":
        width = case["Bc"]
        height = case["Hc"]
        title = "Column section"
        width_label = rf"$B_c$ = {width:.0f} mm"
        height_label = rf"$H_c$ = {height:.0f} mm"
        equivalent_bar_area = (width * height * (case["rho_c"] / 100.0)) / 4.0
        display_radius = min(0.075 * min(width, height), max(0.022 * min(width, height), 0.16 * _equivalent_bar_diameter(equivalent_bar_area)))
        offset = max(cover, 1.8 * display_radius)
        bar_positions = [
            (width / 2.0, height - offset),
            (width - offset, height / 2.0),
            (offset, height / 2.0),
            (width / 2.0, offset),
        ]
        note_lines = [
            rf"$\rho_c$ = {case['rho_c']:.2f}%",
            rf"$A_{{eq}}$ = {equivalent_bar_area:.0f} mm$^2$ / bar",
        ]
    elif member == "beam":
        width = case["Bb"]
        height = case["Hb"]
        title = "Beam section"
        width_label = rf"$B_b$ = {width:.0f} mm"
        height_label = rf"$H_b$ = {height:.0f} mm"
        top_bar_area = width * height * (case["rho_t"] / 100.0)
        bottom_bar_area = width * height * (case["rho_b"] / 100.0)
        top_radius = min(0.075 * min(width, height), max(0.022 * min(width, height), 0.16 * _equivalent_bar_diameter(top_bar_area)))
        bottom_radius = min(0.075 * min(width, height), max(0.022 * min(width, height), 0.16 * _equivalent_bar_diameter(bottom_bar_area)))
        top_offset = max(cover, 1.8 * top_radius)
        bottom_offset = max(cover, 1.8 * bottom_radius)
        bar_positions = [
            (width / 2.0, height - top_offset, top_radius),
            (width / 2.0, bottom_offset, bottom_radius),
        ]
        note_lines = [
            rf"$\rho_t$ = {case['rho_t']:.2f}%   \quad   $\rho_b$ = {case['rho_b']:.2f}%",
            rf"$A_{{eq,top}}$ = {top_bar_area:.0f} mm$^2$   \quad   $A_{{eq,bot}}$ = {bottom_bar_area:.0f} mm$^2$",
        ]
    else:
        raise ValueError("member must be either 'column' or 'beam'.")

    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    ax.set_aspect("equal")

    ax.add_patch(Rectangle((0.0, 0.0), width, height, facecolor="#d9d9d9", edgecolor="#8d8d8d", linewidth=1.8))
    ax.add_patch(
        Rectangle(
            (cover, cover),
            max(width - 2.0 * cover, 1.0),
            max(height - 2.0 * cover, 1.0),
            facecolor="#f3d996",
            edgecolor="#c8aa57",
            linewidth=1.2,
        )
    )

    if member == "column":
        for bar_x, bar_y in bar_positions:
            ax.add_patch(
                Circle(
                    (bar_x, bar_y),
                    display_radius,
                    facecolor="#b22222",
                    edgecolor="#6f1010",
                    linewidth=1.1,
                    zorder=5,
                )
            )
    else:
        for bar_x, bar_y, radius in bar_positions:
            ax.add_patch(
                Circle(
                    (bar_x, bar_y),
                    radius,
                    facecolor="#b22222",
                    edgecolor="#6f1010",
                    linewidth=1.1,
                    zorder=5,
                )
            )

    _draw_section_dimensions(ax, width, height, width_label, height_label)

    ax.text(
        width / 2.0,
        height + 0.10 * height,
        title,
        ha="center",
        va="bottom",
        fontsize=12,
        fontweight="bold",
        color="#1f2a33",
    )
    ax.text(
        width / 2.0,
        -0.33 * height,
        "\n".join(note_lines),
        ha="center",
        va="top",
        fontsize=10,
        color="#333333",
    )

    ax.set_xlim(-0.12 * width, 1.30 * width)
    ax.set_ylim(-0.45 * height, 1.22 * height)
    ax.axis("off")
    fig.tight_layout()
    return fig


def create_force_displacement_figure(force_disp: np.ndarray) -> Any:
    if force_disp.size == 0:
        raise ValueError("Empty force-displacement array.")

    disp = force_disp[:, 0]
    force = force_disp[:, 1] / 1000.0

    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    ax.plot(disp, force, color="darkred", linewidth=2.0)
    ax.set_xlabel("Displacement [mm]")
    ax.set_ylabel("Force [kN]")
    ax.set_title("OpenSees Pushover Curve")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.7)
    fig.tight_layout()
    return fig


def format_prediction_table(prediction_row: Mapping[str, Any]) -> pd.DataFrame:
    ensure_pandas_available()
    ordered_columns = ["alpha", "E_0", "sigma_eps0"]
    return pd.DataFrame(
        [(LABELS.get(column, column), prediction_row[column]) for column in ordered_columns],
        columns=["Parameter", "Value"],
    )


def format_case_table(case: Mapping[str, Any]) -> pd.DataFrame:
    ensure_pandas_available()
    return pd.DataFrame([(column, case[column]) for column in FEATURE_COLUMNS], columns=["Variable", "Value"])


def get_label(name: str) -> str:
    return LABELS.get(name, name.replace("_", " "))


def get_label_html(name: str, include_unit: bool = False) -> str:
    label = DISPLAY_LABELS_HTML.get(name, name)
    unit = DISPLAY_UNITS.get(name, "")
    if include_unit and unit and unit != "-":
        return f"{label} [{unit}]"
    return label


def get_label_math(name: str, include_unit: bool = False) -> str:
    label = DISPLAY_LABELS_MATH.get(name, name)
    unit = DISPLAY_UNITS.get(name, "")
    if include_unit and unit and unit != "-":
        return f"{label} [{unit}]"
    return label


def create_heatmap_figure(
    df: pd.DataFrame,
    value_column: str,
    x_column: str,
    y_column: str,
    highlight_row: Mapping[str, Any] | None = None,
) -> Any:
    plot_df = df.copy()
    grid = plot_df.pivot(index=y_column, columns=x_column, values=value_column).sort_index().sort_index(axis=1)

    fig, ax = plt.subplots(figsize=(7.4, 5.6))

    if value_column == "alpha_cluster":
        image = ax.imshow(
            grid.values,
            origin="lower",
            aspect="auto",
            cmap=ListedColormap(["#355c7d", "#f67280"]),
            vmin=-0.5,
            vmax=1.5,
        )
    else:
        image = ax.imshow(grid.values, origin="lower", aspect="auto", cmap="viridis")

    x_values = grid.columns.to_list()
    y_values = grid.index.to_list()
    x_step = max(1, len(x_values) // 8)
    y_step = max(1, len(y_values) // 8)

    x_ticks = list(range(0, len(x_values), x_step))
    y_ticks = list(range(0, len(y_values), y_step))

    ax.set_xticks(x_ticks)
    ax.set_xticklabels([f"{x_values[i]:.0f}" if abs(x_values[i] - round(x_values[i])) < 1e-6 else f"{x_values[i]:.1f}" for i in x_ticks])
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([f"{y_values[i]:.0f}" if abs(y_values[i] - round(y_values[i])) < 1e-6 else f"{y_values[i]:.1f}" for i in y_ticks])

    ax.set_xlabel(get_label_math(x_column))
    ax.set_ylabel(get_label_math(y_column))
    ax.set_title(get_label_math(value_column))

    if highlight_row is not None:
        highlight_x = float(highlight_row[x_column])
        highlight_y = float(highlight_row[y_column])
        x_pos = min(range(len(x_values)), key=lambda i: abs(float(x_values[i]) - highlight_x))
        y_pos = min(range(len(y_values)), key=lambda i: abs(float(y_values[i]) - highlight_y))
        ax.scatter(x_pos, y_pos, s=120, facecolors="none", edgecolors="red", linewidths=2)

    cbar = plt.colorbar(image, ax=ax)
    cbar.set_label(get_label_math(value_column))
    fig.tight_layout()
    return fig


def run_single_pushover(case_values: Mapping[str, Any], prediction_row: Mapping[str, Any]) -> dict[str, Any]:
    ensure_pandas_available()
    evaluator_path = _first_existing_path(
        GUI_ROOT / "biella_evaluator_opensees.py",
        PYCARET_ROOT / "biella_evaluator_opensees.py",
    )
    if not evaluator_path.exists():
        raise FileNotFoundError(f"OpenSees evaluator not found: {evaluator_path}")

    case = {**sanitize_case_inputs(case_values), **compute_case_derived_values(case_values)}
    case["alpha"] = float(prediction_row["alpha"])
    case["E_0"] = float(prediction_row["E_0"])
    case["sigma_eps0"] = float(prediction_row["sigma_eps0"])

    try:
        evaluator = _load_helper_module("biella_evaluator_opensees", str(evaluator_path))
        force_disp, _ = evaluator.run_pushover(case)
        summary = evaluator.summarize_pushover(case, force_disp)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"The OpenSees run requires the missing Python package '{exc.name}'."
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"Single macro-model execution failed: {exc}") from exc

    force_disp_array = np.asarray(force_disp, dtype=float)
    summary_df = pd.DataFrame(
        [(key, value) for key, value in summary.items()],
        columns=["Metric", "Value"],
    )

    curve_df = pd.DataFrame(force_disp_array, columns=["Displacement", "Force"])
    return {
        "force_disp": force_disp_array,
        "curve_df": curve_df,
        "summary": summary,
        "summary_df": summary_df,
    }
