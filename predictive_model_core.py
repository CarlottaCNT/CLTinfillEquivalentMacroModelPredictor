from __future__ import annotations

from io import BytesIO
from pathlib import Path
import pickle
from typing import Any, Mapping

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd


DEFAULT_MODEL_PATH = Path(__file__).resolve().with_name("model16Var.pkl")
MODEL_PARAMETER_KEYS = ("K", "fy", "alpha", "fres", "mu")

PARAMETER_SPECS: dict[str, dict[str, Any]] = {
    "L": {
        "label": "L",
        "description": "Wall clear length [mm]",
        "min": 4000.0,
        "max": 7000.0,
        "default": 4000.0,
        "step": 50.0,
        "format": "%.0f",
        "type": "float",
    },
    "H": {
        "label": "H",
        "description": "Wall clear height [mm]",
        "min": 3000.0,
        "max": 4200.0,
        "default": 3000.0,
        "step": 50.0,
        "format": "%.0f",
        "type": "float",
    },
    "Bc": {
        "label": "Bc",
        "description": "Column width [mm]",
        "min": 300.0,
        "max": 700.0,
        "default": 300.0,
        "step": 10.0,
        "format": "%.0f",
        "type": "float",
    },
    "Hc": {
        "label": "Hc",
        "description": "Column depth [mm]",
        "min": 300.0,
        "max": 700.0,
        "default": 300.0,
        "step": 10.0,
        "format": "%.0f",
        "type": "float",
    },
    "BbFactor": {
        "label": "Bb/Bc",
        "description": "Beam width factor",
        "min": 1.0,
        "max": 2.0,
        "default": 1.0,
        "step": 0.05,
        "format": "%.2f",
        "type": "float",
    },
    "HbFactor": {
        "label": "L/Hb",
        "description": "Beam slenderness factor",
        "min": 10.0,
        "max": 15.0,
        "default": 10.0,
        "step": 0.1,
        "format": "%.1f",
        "type": "float",
    },
    "CLT_thick": {
        "label": "T_CLT",
        "description": "CLT thickness [mm]",
        "min": 60.0,
        "max": 150.0,
        "default": 60.0,
        "step": 5.0,
        "format": "%.0f",
        "type": "float",
    },
    "rho_beamtop": {
        "label": "rho_top",
        "description": "Top beam reinforcement ratio",
        "min": 0.01,
        "max": 0.04,
        "default": 0.01,
        "step": 0.001,
        "format": "%.3f",
        "type": "float",
    },
    "rho_beambotFactor": {
        "label": "rho_top/rho_bot",
        "description": "Bottom reinforcement factor",
        "min": 1.0 / 3.0,
        "max": 1.0,
        "default": 1.0 / 3.0,
        "step": 0.01,
        "format": "%.3f",
        "type": "float",
    },
    "ni": {
        "label": "eta",
        "description": "Axial load ratio",
        "min": 0.05,
        "max": 0.20,
        "default": 0.05,
        "step": 0.005,
        "format": "%.3f",
        "type": "float",
    },
    "EleLoad": {
        "label": "q",
        "description": "Distributed load [kN/m]",
        "min": 20.0,
        "max": 50.0,
        "default": 20.0,
        "step": 1.0,
        "format": "%.1f",
        "type": "float",
    },
    "rho_col": {
        "label": "rho_col",
        "description": "Column reinforcement ratio",
        "min": 0.04,
        "max": 0.05,
        "default": 0.045,
        "step": 0.001,
        "format": "%.3f",
        "type": "float",
    },
    "fc": {
        "label": "fc",
        "description": "Concrete compressive strength [MPa]",
        "min": -45.0,
        "max": -25.0,
        "default": -25.0,
        "step": 1.0,
        "format": "%.0f",
        "type": "float",
    },
    "Fy": {
        "label": "fy",
        "description": "Steel yield strength [MPa]",
        "min": 350.0,
        "max": 550.0,
        "default": 350.0,
        "step": 5.0,
        "format": "%.0f",
        "type": "float",
    },
    "n_screw_beam": {
        "label": "n_screws,beam",
        "description": "Number of beam screws",
        "min": 30,
        "max": 50,
        "default": 30,
        "step": 1,
        "format": "%d",
        "type": "int",
    },
    "n_screw_col": {
        "label": "n_screws,col",
        "description": "Number of column screws",
        "min": 30,
        "max": 50,
        "default": 30,
        "step": 1,
        "format": "%d",
        "type": "int",
    },
}

ORIGINAL_VAR_NAMES = list(PARAMETER_SPECS.keys())

PARAMETER_GROUPS: dict[str, list[str]] = {
    "Geometry": ["L", "H", "Bc", "Hc", "CLT_thick"],
    "Beam and Loads": ["BbFactor", "HbFactor", "EleLoad", "ni"],
    "Reinforcement": ["rho_beamtop", "rho_beambotFactor", "rho_col", "fc", "Fy"],
    "Connectors": ["n_screw_beam", "n_screw_col"],
}

LATEX_MAPPING = {
    "L": r"$L$",
    "H": r"$H$",
    "Bc": r"$B_{c}$",
    "Hc": r"$H_{c}$",
    "BbFactor": r"$\dfrac{B_{b}}{B_{c}}$",
    "HbFactor": r"$\dfrac{L}{H_{b}}$",
    "CLT_thick": r"$T_{CLT}$",
    "rho_beamtop": r"$\rho_{top}$",
    "rho_beambotFactor": r"$\dfrac{\rho_{top}}{\rho_{bot}}$",
    "ni": r"$\eta$",
    "EleLoad": r"$q$",
    "rho_col": r"$\rho_{col}$",
    "fc": r"$f_{c}$",
    "Fy": r"$f_{y}$",
    "n_screw_beam": r"$n_{screws,beam}$",
    "n_screw_col": r"$n_{screws,col}$",
}


def default_parameter_values() -> dict[str, float]:
    defaults: dict[str, float] = {}
    for name, spec in PARAMETER_SPECS.items():
        value = spec["default"]
        defaults[name] = int(value) if spec["type"] == "int" else float(value)
    return defaults


def ensure_pandas_available() -> None:
    if hasattr(pd, "DataFrame"):
        return

    source = getattr(pd, "__file__", None) or "namespace package"
    raise RuntimeError(
        "pandas is not fully available in the current Python environment. "
        f"Current import source: {source}. Install a complete pandas build in the "
        "same environment used by Streamlit and retry."
    )


def clamp_parameter_values(values: Mapping[str, Any]) -> dict[str, float]:
    clamped: dict[str, float] = {}
    for name, spec in PARAMETER_SPECS.items():
        raw_value = values.get(name, spec["default"])
        if spec["type"] == "int":
            numeric_value = int(round(float(raw_value)))
            bounded_value = max(int(spec["min"]), min(numeric_value, int(spec["max"])))
        else:
            numeric_value = float(raw_value)
            bounded_value = max(float(spec["min"]), min(numeric_value, float(spec["max"])))
        clamped[name] = bounded_value
    return clamped


def load_models(model_path: str | Path | None = None, model_bytes: bytes | None = None) -> Any:
    if model_bytes is not None:
        source = BytesIO(model_bytes)
        try:
            return pickle.load(source)
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                f"The model requires the missing Python package '{exc.name}'. "
                "Install the dependency and retry."
            ) from exc
        except Exception as exc:
            raise RuntimeError(f"Unable to load the uploaded model: {exc}") from exc

    path = Path(model_path or DEFAULT_MODEL_PATH)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    try:
        with path.open("rb") as handle:
            return pickle.load(handle)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"The model at '{path.name}' requires the missing Python package '{exc.name}'. "
            "Install the dependency and retry."
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"Unable to load model from '{path}': {exc}") from exc


def compute_derived_values(values: Mapping[str, Any]) -> dict[str, float]:
    params = clamp_parameter_values(values)

    hb = params["L"] / params["HbFactor"]
    bb = params["Bc"] * params["BbFactor"]
    rho_bot = params["rho_beamtop"] * params["rho_beambotFactor"]
    j_b = (hb**3) * bb / 12.0
    j_c = (params["Hc"] ** 3) * params["Bc"] / 12.0
    spacing_col = params["H"] / (params["n_screw_col"] + 1)
    spacing_beam = params["L"] / (params["n_screw_beam"] + 1)
    axial_load = (params["Bc"] * params["Hc"] * params["fc"] * params["ni"]) / 1000.0

    return {
        "Hb": hb,
        "Bb": bb,
        "rho_bot": rho_bot,
        "Jb": j_b,
        "Jc": j_c,
        "spacing_screws_col": spacing_col,
        "spacing_screws_beam": spacing_beam,
        "N": axial_load,
    }


def build_model_input(values: Mapping[str, Any]) -> pd.DataFrame:
    ensure_pandas_available()
    params = clamp_parameter_values(values)
    df_input = pd.DataFrame([[params[name] for name in ORIGINAL_VAR_NAMES]], columns=ORIGINAL_VAR_NAMES)
    df_input.rename(columns=LATEX_MAPPING, inplace=True)

    df_input[r"$H_{b}$"] = df_input[r"$L$"] / df_input[r"$\dfrac{L}{H_{b}}$"]
    del df_input[r"$\dfrac{L}{H_{b}}$"]

    df_input[r"$B_{b}$"] = df_input[r"$B_{c}$"] * df_input[r"$\dfrac{B_{b}}{B_{c}}$"]
    del df_input[r"$\dfrac{B_{b}}{B_{c}}$"]

    df_input[r"$\rho_{bot}$"] = df_input[r"$\rho_{top}$"] * df_input[r"$\dfrac{\rho_{top}}{\rho_{bot}}$"]
    del df_input[r"$\dfrac{\rho_{top}}{\rho_{bot}}$"]

    df_input[r"$J_{b}$"] = (df_input[r"$H_{b}$"] ** 3) * df_input[r"$B_{b}$"] / 12.0
    del df_input[r"$H_{b}$"]
    del df_input[r"$B_{b}$"]

    df_input[r"$J_{c}$"] = (df_input[r"$H_{c}$"] ** 3) * df_input[r"$B_{c}$"] / 12.0
    del df_input[r"$H_{c}$"]
    del df_input[r"$B_{c}$"]

    df_input[r"$spacing_{screws,col}$"] = df_input[r"$H$"] / (df_input[r"$n_{screws,col}$"] + 1)
    del df_input[r"$n_{screws,col}$"]

    df_input[r"$spacing_{screws,beam}$"] = df_input[r"$L$"] / (df_input[r"$n_{screws,beam}$"] + 1)
    del df_input[r"$n_{screws,beam}$"]

    return df_input


def _normalize_key(name: str) -> str:
    return "".join(char.lower() for char in str(name) if char.isalnum())


def _extract_response_parameters(
    prediction_items: list[tuple[str, float]]
) -> tuple[dict[str, float], dict[str, str], bool]:
    normalized_lookup = {_normalize_key(key): (key, value) for key, value in prediction_items}
    aliases = {
        "K": ("k", "stiffness"),
        "fy": ("fy", "yield", "yieldforce"),
        "alpha": ("alpha",),
        "fres": ("fres", "residual", "residualforce"),
        "mu": ("mu", "ductility"),
    }

    extracted: dict[str, float] = {}
    key_sources: dict[str, str] = {}
    for parameter, candidates in aliases.items():
        for candidate in candidates:
            if candidate in normalized_lookup:
                source_key, source_value = normalized_lookup[candidate]
                extracted[parameter] = source_value
                key_sources[parameter] = source_key
                break

    if len(extracted) == len(MODEL_PARAMETER_KEYS):
        return extracted, key_sources, False

    fallback_items = prediction_items[: len(MODEL_PARAMETER_KEYS)]
    if len(fallback_items) < len(MODEL_PARAMETER_KEYS):
        raise ValueError(
            f"At least {len(MODEL_PARAMETER_KEYS)} model outputs are required, "
            f"but only {len(fallback_items)} were found."
        )

    extracted = {
        parameter: float(value)
        for parameter, (_, value) in zip(MODEL_PARAMETER_KEYS, fallback_items, strict=True)
    }
    key_sources = {
        parameter: key
        for parameter, (key, _) in zip(MODEL_PARAMETER_KEYS, fallback_items, strict=True)
    }
    return extracted, key_sources, True


def predict_response(models: Any, values: Mapping[str, Any]) -> dict[str, Any]:
    if not hasattr(models, "items"):
        raise TypeError("Loaded model object must behave like a dictionary of estimators.")

    df_input = build_model_input(values)
    prediction_items: list[tuple[str, float]] = []

    for key, model in models.items():
        try:
            prediction = model.predict(df_input)
            prediction_value = float(prediction[0])
        except Exception as exc:
            raise RuntimeError(f"Prediction failed for model '{key}': {exc}") from exc
        prediction_items.append((str(key), prediction_value))

    response_parameters, key_sources, used_order_fallback = _extract_response_parameters(prediction_items)

    stiffness = response_parameters["K"]
    yield_force = response_parameters["fy"]
    alpha = response_parameters["alpha"]
    residual_force = response_parameters["fres"]
    ductility = response_parameters["mu"]

    if stiffness == 0:
        raise ValueError("Predicted stiffness K is zero, so uy cannot be computed.")
    if alpha == 0:
        raise ValueError("Predicted alpha is zero, so ures cannot be computed.")

    uy = yield_force / stiffness
    fmax = yield_force
    umax = uy * ductility
    ures = umax + ((residual_force - fmax) / (stiffness * alpha))
    fu = residual_force
    uu = ures * 2.0

    point_results = pd.DataFrame(
        [
            ("uy [mm]", uy),
            ("fy [N]", yield_force),
            ("umax [mm]", umax),
            ("fmax [N]", fmax),
            ("ures [mm]", ures),
            ("fres [N]", residual_force),
            ("uu [mm]", uu),
            ("fu [N]", fu),
        ],
        columns=["Parameter", "Value"],
    )

    curve_points = pd.DataFrame(
        {
            "Displacement [mm]": [0.0, uy, umax, ures, uu],
            "Force [kN]": [0.0, yield_force / 1000.0, fmax / 1000.0, residual_force / 1000.0, fu / 1000.0],
        }
    )

    raw_predictions = pd.DataFrame(prediction_items, columns=["Output", "Value"])

    return {
        "model_input": df_input,
        "raw_predictions": raw_predictions,
        "response_parameters": response_parameters,
        "response_parameter_sources": key_sources,
        "used_order_fallback": used_order_fallback,
        "point_results": point_results,
        "curve_points": curve_points,
        "derived_values": compute_derived_values(values),
    }


def _draw_dimension(
    ax: Any,
    start: tuple[float, float],
    end: tuple[float, float],
    text: str,
    text_position: tuple[float, float],
) -> None:
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={"arrowstyle": "<->", "color": "dimgray", "lw": 1.2},
    )
    ax.text(text_position[0], text_position[1], text, fontsize=9, color="dimgray", ha="center", va="center")


def create_geometry_figure(values: Mapping[str, Any]) -> Any:
    params = clamp_parameter_values(values)
    derived = compute_derived_values(params)

    length = params["L"]
    height = params["H"]
    column_depth = params["Hc"]
    beam_depth = derived["Hb"]
    outer_width = length + 2.0 * column_depth
    outer_height = height + 2.0 * beam_depth

    fig, ax = plt.subplots(figsize=(8.4, 6.0))
    ax.set_aspect("equal")

    panel_x = column_depth
    panel_y = beam_depth

    beam_color = "#d7d7d7"
    panel_color = "#f3deb2"

    ax.add_patch(Rectangle((0, 0), outer_width, beam_depth, facecolor=beam_color, edgecolor="#b7b7b7"))
    ax.add_patch(
        Rectangle((0, beam_depth + height), outer_width, beam_depth, facecolor=beam_color, edgecolor="#b7b7b7")
    )
    ax.add_patch(Rectangle((0, 0), column_depth, outer_height, facecolor=beam_color, edgecolor="#b7b7b7"))
    ax.add_patch(
        Rectangle((column_depth + length, 0), column_depth, outer_height, facecolor=beam_color, edgecolor="#b7b7b7")
    )
    ax.add_patch(Rectangle((panel_x, panel_y), length, height, facecolor=panel_color, edgecolor="#8f8f8f", lw=1.5))

    beam_screw_spacing = length / (params["n_screw_beam"] + 1)
    for index in range(1, int(params["n_screw_beam"]) + 1):
        screw_x = panel_x + index * beam_screw_spacing
        ax.plot(screw_x, panel_y, marker="o", color="#2c6da4", markersize=3)
        ax.plot(screw_x, panel_y + height, marker="o", color="#2c6da4", markersize=3)

    col_screw_spacing = height / (params["n_screw_col"] + 1)
    for index in range(1, int(params["n_screw_col"]) + 1):
        screw_y = panel_y + index * col_screw_spacing
        ax.plot(panel_x, screw_y, marker="o", color="#2c6da4", markersize=3)
        ax.plot(panel_x + length, screw_y, marker="o", color="#2c6da4", markersize=3)

    arrow_y0 = outer_height + 0.08 * outer_height
    arrow_y1 = outer_height + 0.005 * outer_height
    for arrow_x in (column_depth / 2.0, column_depth + length + column_depth / 2.0):
        ax.annotate(
            "",
            xy=(arrow_x, arrow_y1),
            xytext=(arrow_x, arrow_y0),
            arrowprops={"arrowstyle": "-|>", "lw": 1.8, "color": "firebrick"},
        )
        ax.text(
            arrow_x,
            outer_height + 0.11 * outer_height,
            f"N = {derived['N']:.2f} kN",
            ha="center",
            va="bottom",
            fontsize=9,
            color="firebrick",
        )

    distributed_arrows = max(4, min(18, int(length / 250.0)))
    for index in range(distributed_arrows):
        arrow_x = panel_x + (index + 0.5) * length / distributed_arrows
        ax.annotate(
            "",
            xy=(arrow_x, outer_height),
            xytext=(arrow_x, outer_height + 0.07 * outer_height),
            arrowprops={"arrowstyle": "-|>", "lw": 1.3, "color": "darkslategray"},
        )
    ax.text(
        panel_x + length / 2.0,
        outer_height + 0.15 * outer_height,
        f"q = {params['EleLoad']:.2f} kN/m",
        ha="center",
        va="bottom",
        fontsize=10,
        color="darkslategray",
    )

    _draw_dimension(
        ax,
        (panel_x, -0.08 * outer_height),
        (panel_x + length, -0.08 * outer_height),
        f"L = {length:.0f} mm",
        (panel_x + length / 2.0, -0.13 * outer_height),
    )
    _draw_dimension(
        ax,
        (outer_width + 0.05 * outer_width, panel_y),
        (outer_width + 0.05 * outer_width, panel_y + height),
        f"H = {height:.0f} mm",
        (outer_width + 0.10 * outer_width, panel_y + height / 2.0),
    )
    _draw_dimension(
        ax,
        (0.0, -0.02 * outer_height),
        (column_depth, -0.02 * outer_height),
        f"Hc = {column_depth:.0f} mm",
        (column_depth / 2.0, -0.06 * outer_height),
    )
    _draw_dimension(
        ax,
        (outer_width + 0.18 * outer_width, 0.0),
        (outer_width + 0.18 * outer_width, beam_depth),
        f"Hb = {beam_depth:.0f} mm",
        (outer_width + 0.24 * outer_width, beam_depth / 2.0),
    )

    ax.set_xlim(-0.08 * outer_width, outer_width + 0.28 * outer_width)
    ax.set_ylim(-0.18 * outer_height, outer_height + 0.23 * outer_height)
    ax.axis("off")
    fig.tight_layout()
    return fig


def create_force_displacement_figure(curve_points: pd.DataFrame) -> Any:
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.plot(curve_points["Displacement [mm]"], curve_points["Force [kN]"], color="darkred", linewidth=2.0)
    ax.scatter(curve_points["Displacement [mm]"], curve_points["Force [kN]"], color="darkslategray", zorder=3)

    for _, row in curve_points.iterrows():
        ax.annotate(
            f"({row['Displacement [mm]']:.2f}, {row['Force [kN]']:.2f})",
            (row["Displacement [mm]"], row["Force [kN]"]),
            textcoords="offset points",
            xytext=(6, -12),
            ha="left",
            fontsize=9,
            color="darkslategray",
        )

    ax.set_title("Predicted Force-Displacement Curve")
    ax.set_xlabel("Displacement [mm]")
    ax.set_ylabel("Force [kN]")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.7)
    fig.tight_layout()
    return fig
