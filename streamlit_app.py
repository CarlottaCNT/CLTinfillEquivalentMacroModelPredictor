from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np
import pandas as pd
import streamlit as st

try:
    from biella_model_core import (
        FEATURE_COLUMNS,
        PARAMETER_GROUPS,
        PARAMETER_SPECS,
        build_constitutive_law_points,
        build_project_grid,
        compute_case_derived_values,
        create_constitutive_law_figure,
        create_force_displacement_figure,
        create_geometry_figure,
        create_heatmap_figure,
        default_feature_values,
        get_label,
        get_label_html,
        load_ml_models,
        predict_biella_grid,
        predict_biella_parameters,
        run_single_pushover,
        sanitize_case_inputs,
        domain_warnings,
    )
    from gap_model_core import (
        build_gap_curve_export,
        build_gap_parameter_export,
        create_gap_figure,
        get_gap_label_html,
        load_gap_models,
        predict_gap_parameters,
    )
except ModuleNotFoundError:
    from GUI.biella_model_core import (
        FEATURE_COLUMNS,
        PARAMETER_GROUPS,
        PARAMETER_SPECS,
        build_constitutive_law_points,
        build_project_grid,
        compute_case_derived_values,
        create_constitutive_law_figure,
        create_force_displacement_figure,
        create_geometry_figure,
        create_heatmap_figure,
        default_feature_values,
        get_label,
        get_label_html,
        load_ml_models,
        predict_biella_grid,
        predict_biella_parameters,
        run_single_pushover,
        sanitize_case_inputs,
        domain_warnings,
    )
    from GUI.gap_model_core import (
        build_gap_curve_export,
        build_gap_parameter_export,
        create_gap_figure,
        get_gap_label_html,
        load_gap_models,
        predict_gap_parameters,
    )


UI_VERSION = "4.0 CLT PANEL EDITION"


st.set_page_config(
    page_title=f"Perimeter-Screwed CLT Panel Predictor · {UI_VERSION}",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --navy: #102a43;
            --blue: #176b87;
            --cyan: #00a8a8;
            --orange: #f59e0b;
            --coral: #ef6c57;
            --ink: #152532;
            --muted: #667784;
            --line: #d8e4eb;
            --paper: #ffffff;
            --canvas: #f3f7fa;
            --soft-blue: #eaf5fa;
            --soft-orange: #fff4df;
            --success: #16876b;
        }

        .stApp {
            background:
                radial-gradient(circle at 92% 5%, rgba(0, 168, 168, 0.10), transparent 26rem),
                radial-gradient(circle at 8% 92%, rgba(245, 158, 11, 0.09), transparent 28rem),
                var(--canvas);
        }

        .block-container {
            max-width: 1540px;
            padding-top: 1.2rem;
            padding-bottom: 3rem;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #102a43 0%, #174f68 55%, #176b87 100%);
            border-right: 0;
        }

        [data-testid="stSidebar"] * {
            color: #f8fbfd;
        }

        [data-testid="stSidebar"] .stCaption,
        [data-testid="stSidebar"] small {
            color: #c7dce7 !important;
        }

        [data-testid="stSidebar"] details {
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-radius: 12px;
            margin-bottom: 0.65rem;
            overflow: hidden;
        }

        [data-testid="stSidebar"] details[open] {
            background: rgba(255, 255, 255, 0.12);
        }

        [data-testid="stSidebar"] div[data-baseweb="slider"] > div > div {
            background-color: rgba(255, 255, 255, 0.35);
        }

        [data-testid="stSidebar"] div[data-baseweb="slider"] div[role="slider"] {
            background: var(--orange);
            border-color: #ffffff;
            box-shadow: 0 0 0 3px rgba(245, 158, 11, 0.24);
        }

        [data-testid="stSidebar"] input {
            background: rgba(255, 255, 255, 0.96) !important;
            color: var(--ink) !important;
            border-radius: 8px !important;
        }

        [data-testid="stSidebar"] [data-testid="stSelectbox"] label p {
            color: #ffffff !important;
            font-weight: 800 !important;
            letter-spacing: 0.01em;
        }

        [data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
            min-height: 3rem;
            background: linear-gradient(110deg, rgba(0, 168, 168, 0.72), rgba(23, 107, 135, 0.88)) !important;
            border: 1px solid rgba(123, 237, 222, 0.90) !important;
            border-radius: 11px !important;
            box-shadow: 0 8px 18px rgba(5, 28, 43, 0.22);
        }

        [data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] span,
        [data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] svg {
            color: #ffffff !important;
            fill: #ffffff !important;
            font-weight: 750 !important;
        }

        div[data-baseweb="popover"] ul {
            background: #f8fcfd !important;
            border: 1px solid #b8cfd9;
            box-shadow: 0 16px 34px rgba(16, 42, 67, 0.20);
        }

        div[data-baseweb="popover"] li,
        div[data-baseweb="popover"] li span {
            color: var(--ink) !important;
        }

        .app-hero {
            position: relative;
            overflow: hidden;
            padding: 1.45rem 1.65rem;
            margin-bottom: 1.1rem;
            border-radius: 18px;
            background: linear-gradient(115deg, #102a43 0%, #176b87 63%, #00a8a8 100%);
            box-shadow: 0 16px 40px rgba(16, 42, 67, 0.17);
            color: #ffffff;
        }

        .app-hero::after {
            content: "";
            position: absolute;
            width: 18rem;
            height: 18rem;
            right: -5rem;
            top: -8rem;
            border-radius: 999px;
            background: rgba(255,255,255,0.10);
        }

        .app-kicker {
            margin: 0 0 0.4rem 0;
            font-size: 0.76rem;
            font-weight: 800;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: #bcecf0;
        }

        .app-title {
            margin: 0;
            font-size: clamp(1.8rem, 3vw, 2.65rem);
            line-height: 1.06;
            letter-spacing: -0.035em;
            color: #ffffff;
        }

        .app-subtitle {
            max-width: 59rem;
            margin: 0.7rem 0 0 0;
            color: #dceef5;
            font-size: 1rem;
            line-height: 1.5;
        }

        .status-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin-top: 1rem;
        }

        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            padding: 0.38rem 0.7rem;
            border-radius: 999px;
            background: rgba(255,255,255,0.14);
            border: 1px solid rgba(255,255,255,0.22);
            color: #ffffff;
            font-size: 0.82rem;
            font-weight: 650;
        }

        .status-dot {
            width: 0.52rem;
            height: 0.52rem;
            border-radius: 50%;
            background: #61e7c8;
            box-shadow: 0 0 0 3px rgba(97, 231, 200, 0.16);
        }

        .status-dot.warning {
            background: #ffc857;
            box-shadow: 0 0 0 3px rgba(255, 200, 87, 0.16);
        }

        h1, h2, h3 {
            color: var(--ink);
            letter-spacing: -0.025em;
        }

        h2 { margin-top: 0.35rem !important; }
        h3 { margin-top: 0.3rem !important; }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: linear-gradient(145deg, rgba(248, 252, 253, 0.98), rgba(237, 247, 250, 0.96));
            border: 1px solid rgba(184, 207, 219, 0.88);
            border-radius: 16px;
            box-shadow: 0 10px 26px rgba(26, 63, 86, 0.10);
        }

        [data-testid="stImage"] {
            padding: 0.7rem;
            overflow: hidden;
            border: 1px solid rgba(184, 207, 219, 0.88);
            border-radius: 16px;
            background: linear-gradient(145deg, #f8fcfd, #edf7fa);
            box-shadow: 0 10px 26px rgba(26, 63, 86, 0.10);
        }

        [data-testid="stImage"] img {
            border-radius: 11px;
        }

        .section-kicker {
            margin-bottom: 0.18rem;
            color: var(--cyan);
            font-size: 0.76rem;
            font-weight: 800;
            letter-spacing: 0.11em;
            text-transform: uppercase;
        }

        .section-note {
            color: var(--muted);
            margin-top: -0.3rem;
            margin-bottom: 0.75rem;
        }

        button[data-baseweb="tab"] {
            min-height: 3.05rem;
            padding-left: 1.15rem;
            padding-right: 1.15rem;
            font-weight: 750;
            color: #536773;
        }

        button[data-baseweb="tab"][aria-selected="true"] {
            color: var(--blue);
        }

        div[data-baseweb="tab-highlight"] {
            background-color: var(--orange);
        }

        .stButton > button,
        .stDownloadButton > button {
            min-height: 2.8rem;
            border-radius: 11px;
            font-weight: 780;
            transition: transform 0.12s ease, box-shadow 0.12s ease, filter 0.12s ease;
        }

        .stButton > button {
            border: 1px solid #bfd3de;
            background: linear-gradient(145deg, #ffffff, #edf6f9);
            color: var(--blue);
            box-shadow: 0 6px 14px rgba(20, 70, 95, 0.08);
        }

        .stDownloadButton > button {
            color: #ffffff !important;
            border: 0;
            background: linear-gradient(105deg, #176b87 0%, #00a8a8 62%, #19b99f 100%);
            box-shadow: 0 9px 20px rgba(0, 132, 145, 0.23);
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover {
            transform: translateY(-2px);
            filter: saturate(1.08);
        }

        .stButton > button:hover {
            box-shadow: 0 9px 20px rgba(20, 70, 95, 0.15);
            border-color: var(--cyan);
            color: var(--blue);
        }

        .stDownloadButton > button:hover {
            color: #ffffff !important;
            box-shadow: 0 12px 24px rgba(0, 132, 145, 0.30);
        }

        .stButton > button[kind="primary"] {
            color: #ffffff;
            background: linear-gradient(100deg, #e98610, var(--orange) 52%, #ef6c57);
            border: 0;
            box-shadow: 0 9px 20px rgba(229, 126, 15, 0.24);
        }

        [data-testid="stSidebar"] .stButton > button {
            color: #ffffff;
            border: 1px solid rgba(255, 255, 255, 0.28);
            background: linear-gradient(105deg, rgba(245, 158, 11, 0.95), rgba(239, 108, 87, 0.95));
            box-shadow: 0 8px 18px rgba(6, 31, 49, 0.22);
        }

        .parameter-label {
            font-size: 0.92rem;
            font-weight: 700;
            color: #ffffff;
            margin: 0.52rem 0 0.13rem 0;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
        }

        .parameter-label .label-text { flex: 1; }

        .parameter-label .unit {
            color: #cce3eb;
            font-weight: 550;
            margin-left: 0.2rem;
        }

        .parameter-help {
            position: relative;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 1.16rem;
            height: 1.16rem;
            border-radius: 999px;
            background: var(--orange);
            color: #ffffff;
            font-size: 0.76rem;
            font-weight: 800;
            cursor: help;
            flex-shrink: 0;
        }

        .parameter-help .tooltip {
            visibility: hidden;
            opacity: 0;
            transition: opacity 0.15s ease;
            position: absolute;
            right: 1.45rem;
            top: 50%;
            transform: translateY(-50%);
            width: 15rem;
            background: #ffffff;
            color: var(--ink);
            padding: 0.65rem 0.72rem;
            border-radius: 0.6rem;
            font-size: 0.78rem;
            line-height: 1.4;
            z-index: 50;
            box-shadow: 0 12px 28px rgba(0, 0, 0, 0.22);
            text-align: left;
        }

        .parameter-help:hover .tooltip {
            visibility: visible;
            opacity: 1;
        }

        .macro-table {
            width: 100%;
            border-collapse: separate;
            border-spacing: 0;
            overflow: hidden;
            font-size: 0.94rem;
            margin-top: 0.25rem;
            border: 1px solid var(--line);
            border-radius: 12px;
            background: #ffffff;
        }

        .macro-table th {
            text-align: left;
            padding: 0.72rem 0.86rem;
            color: var(--navy);
            background: linear-gradient(90deg, var(--soft-blue), #f7fbfd);
            border-bottom: 1px solid var(--line);
        }

        .macro-table td {
            padding: 0.68rem 0.86rem;
            color: #314653;
            border-bottom: 1px solid #eaf0f4;
        }

        .macro-table tr:last-child td { border-bottom: none; }

        .macro-table tr:hover td { background: #f7fbfd; }

        .prediction-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
            width: 100%;
            margin: 0.2rem 0 1rem 0;
        }

        .prediction-card {
            position: relative;
            overflow: hidden;
            min-height: 9.2rem;
            padding: 1.15rem 1.25rem 1.05rem 1.25rem;
            border: 1px solid rgba(169, 199, 212, 0.92);
            border-radius: 16px;
            background: linear-gradient(145deg, rgba(250, 253, 254, 0.98), rgba(230, 244, 248, 0.98));
            box-shadow: 0 10px 25px rgba(26, 63, 86, 0.11);
        }

        .prediction-card::before {
            content: "";
            position: absolute;
            inset: 0 0 auto 0;
            height: 0.34rem;
            background: linear-gradient(90deg, var(--blue), var(--cyan));
        }

        .prediction-card:nth-child(2)::before {
            background: linear-gradient(90deg, var(--cyan), #27b99d);
        }

        .prediction-card:nth-child(3)::before {
            background: linear-gradient(90deg, var(--orange), var(--coral));
        }

        .prediction-symbol {
            color: var(--navy);
            font-family: Georgia, "Times New Roman", serif;
            font-size: 1.18rem;
            font-weight: 700;
            line-height: 1.2;
        }

        .prediction-name {
            margin-top: 0.18rem;
            color: var(--muted);
            font-size: 0.86rem;
            font-weight: 650;
        }

        .prediction-value {
            margin-top: 0.78rem;
            color: var(--blue);
            font-size: clamp(1.55rem, 2.4vw, 2.25rem);
            font-weight: 850;
            letter-spacing: -0.035em;
            line-height: 1.05;
            font-variant-numeric: tabular-nums;
            overflow-wrap: anywhere;
        }

        .prediction-card:nth-child(2) .prediction-value { color: #087e7f; }
        .prediction-card:nth-child(3) .prediction-value { color: #c96b09; }

        .macro-table td:last-child,
        .macro-table th:last-child {
            text-align: right;
            white-space: nowrap;
            font-variant-numeric: tabular-nums;
        }

        .sidebar-group-note {
            margin: 0.45rem 0 0.85rem 0;
            padding: 0.65rem 0.72rem;
            border-radius: 10px;
            background: rgba(255, 255, 255, 0.10);
            border: 1px solid rgba(255, 255, 255, 0.15);
            color: #d8edf3;
            font-size: 0.82rem;
            line-height: 1.4;
        }

        .sidebar-brand {
            padding: 0.2rem 0 0.55rem 0;
        }

        .sidebar-brand h2 {
            color: #ffffff !important;
            margin: 0;
            font-size: 1.25rem;
        }

        .sidebar-brand p {
            margin: 0.35rem 0 0 0;
            color: #c7dce7;
            font-size: 0.84rem;
            line-height: 1.4;
        }

        [data-testid="stAlert"] {
            border-radius: 12px;
        }

        @media (max-width: 900px) {
            .app-hero { padding: 1.15rem; }
            .app-title { font-size: 1.8rem; }
            .block-container { padding-left: 1rem; padding-right: 1rem; }
            .prediction-grid { grid-template-columns: 1fr; }
            .prediction-card { min-height: auto; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_app_header() -> None:
    st.markdown(
        """
        <section class="app-hero">
            <p class="app-kicker">Equivalent macro-model and interface gap laws for perimeter-screwed CLT infill panels</p>
            <h1 class="app-title">Perimeter-Screwed CLT Infill Panel ML Predictor</h1>
            <p class="app-subtitle">
                Machine-learning design tool for a cross-laminated timber panel connected by screws
                along its full perimeter to the surrounding reinforced-concrete frame. Predict the
                equivalent macro-model, beam and column interface gap laws, and pushover response.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_section_heading(kicker: str, title: str, note: str | None = None) -> None:
    st.markdown(f"<div class='section-kicker'>{kicker}</div>", unsafe_allow_html=True)
    st.subheader(title)
    if note:
        st.markdown(f"<div class='section-note'>{note}</div>", unsafe_allow_html=True)


def widget_keys(name: str) -> tuple[str, str]:
    return f"{name}__slider", f"{name}__input"


def clamp_parameter_value(name: str, value: float) -> float:
    spec = PARAMETER_SPECS[name]
    return max(float(spec["min"]), min(float(spec["max"]), float(value)))


def initialize_session_state() -> None:
    for name, value in default_feature_values().items():
        slider_key, input_key = widget_keys(name)
        st.session_state.setdefault(name, value)
        st.session_state.setdefault(slider_key, value)
        st.session_state.setdefault(input_key, value)


def reset_parameters() -> None:
    for name, value in default_feature_values().items():
        slider_key, input_key = widget_keys(name)
        st.session_state[name] = value
        st.session_state[slider_key] = value
        st.session_state[input_key] = value


def sync_from_slider(name: str) -> None:
    slider_key, input_key = widget_keys(name)
    value = clamp_parameter_value(name, st.session_state[slider_key])
    st.session_state[name] = value
    st.session_state[slider_key] = value
    st.session_state[input_key] = value


def sync_from_input(name: str) -> None:
    slider_key, input_key = widget_keys(name)
    value = clamp_parameter_value(name, st.session_state[input_key])
    st.session_state[name] = value
    st.session_state[slider_key] = value
    st.session_state[input_key] = value


@st.cache_resource(show_spinner=False)
def load_default_models() -> object:
    return load_ml_models()


@st.cache_resource(show_spinner=False)
def load_default_gap_models() -> object:
    return load_gap_models()


def format_parameter_value(name: str, value: float) -> str:
    spec = PARAMETER_SPECS.get(name)
    if spec is not None:
        return spec["format"] % float(value)
    return f"{float(value):.4f}"


FIGURE_BACKGROUND = "#f3f9fb"


def style_figure_for_dashboard(fig):
    """Blend Matplotlib outputs into the dashboard cards without changing engineering content."""
    fig.patch.set_facecolor(FIGURE_BACKGROUND)
    for ax in fig.axes:
        ax.set_facecolor(FIGURE_BACKGROUND)
        ax.tick_params(colors="#405967")
        ax.xaxis.label.set_color("#314b59")
        ax.yaxis.label.set_color("#314b59")
        ax.title.set_color("#173f55")
        for spine in ax.spines.values():
            spine.set_color("#abc3cf")
        legend = ax.get_legend()
        if legend is not None:
            frame = legend.get_frame()
            frame.set_facecolor("#f8fcfd")
            frame.set_edgecolor("#bfd3de")
    return fig


def show_figure(fig, *, figsize: tuple[float, float] | None = None) -> None:
    """Render figures on a fixed canvas so paired dashboard panels have identical heights."""
    style_figure_for_dashboard(fig)
    if figsize is not None:
        fig.set_size_inches(*figsize, forward=True)
    st.pyplot(
        fig,
        use_container_width=True,
        bbox_inches=None,
        dpi=160,
    )
    plt.close(fig)


def render_html_table(dataframe: pd.DataFrame) -> None:
    st.markdown(
        dataframe.to_html(index=False, escape=False, classes="macro-table"),
        unsafe_allow_html=True,
    )


def build_input_table(values: dict[str, float]) -> pd.DataFrame:
    rows = []
    for name in FEATURE_COLUMNS:
        rows.append(
            {
                "Parameter": get_label_html(name, include_unit=True),
                "Value": format_parameter_value(name, values[name]),
            }
        )
    return pd.DataFrame(rows)


def build_macro_model_table(prediction_row: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Parameter": get_label_html("alpha"), "Value": f"{float(prediction_row['alpha']):.4f}"},
            {"Parameter": get_label_html("E_0"), "Value": f"{float(prediction_row['E_0']):.4f}"},
            {
                "Parameter": get_label_html("sigma_eps0"),
                "Value": f"{float(prediction_row['sigma_eps0']):.4f}",
            },
        ]
    )


def render_macro_parameter_cards(prediction_row: dict[str, float]) -> None:
    """Show the three macro-model outputs in one full-width row."""
    alpha = float(prediction_row["alpha"])
    e_0 = float(prediction_row["E_0"])
    sigma_eps0 = float(prediction_row["sigma_eps0"])
    st.markdown(
        f"""
        <div class="prediction-grid">
            <div class="prediction-card">
                <div class="prediction-symbol">&alpha;</div>
                <div class="prediction-name">Softening slope</div>
                <div class="prediction-value">{alpha:,.4f}</div>
            </div>
            <div class="prediction-card">
                <div class="prediction-symbol">E<sub>0</sub></div>
                <div class="prediction-name">Initial stiffness</div>
                <div class="prediction-value">{e_0:,.4f}</div>
            </div>
            <div class="prediction-card">
                <div class="prediction-symbol">&sigma;<sub>&epsilon;0</sub></div>
                <div class="prediction-name">Reference stress</div>
                <div class="prediction-value">{sigma_eps0:,.4f}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_gap_parameter_table(prediction_row: dict[str, float]) -> pd.DataFrame:
    contact = prediction_row["contact_drift_hf_gap"]
    return pd.DataFrame(
        [
            {"Parameter": "Regime", "Value": str(prediction_row["regime"])},
            {"Parameter": get_gap_label_html("m1", include_unit=True) + " (CatBoost)", "Value": f"{float(prediction_row['m1']):.3e}"},
            {"Parameter": get_gap_label_html("knee", include_unit=True), "Value": f"{float(prediction_row['knee']):.2f}"},
            {"Parameter": get_gap_label_html("m2", include_unit=True), "Value": f"{float(prediction_row['m2']):.3e}"},
            {"Parameter": f"Reference length {'L' if prediction_row['member'] == 'beam' else 'H'} [mm]", "Value": f"{float(prediction_row['span_mm']):.0f}"},
            {"Parameter": "Required clearance G [mm]", "Value": f"{float(prediction_row['required_clearance_mm']):.1f}"},
            {"Parameter": "Drift at which closure reaches 20 mm [%]", "Value": "not reached" if contact is None else f"{float(contact):.2f}"},
        ]
    )


def _equivalent_bar_diameter(bar_area: float) -> float:
    if bar_area <= 0.0:
        return 0.0
    return float(np.sqrt((4.0 * bar_area) / np.pi))


def _draw_section_dimensions(ax, width: float, height: float, width_label: str, height_label: str) -> None:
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


def create_section_figure(values: dict[str, float], member: str):
    case = sanitize_case_inputs(values)
    cover = min(30.0, 0.12 * min(case["Bc"], case["Hc"], case["Bb"], case["Hb"]))

    if member == "column":
        width = case["Bc"]
        height = case["Hc"]
        title = "Column section"
        width_label = rf"$B_c$ = {width:.0f} mm"
        height_label = rf"$H_c$ = {height:.0f} mm"
        equivalent_bar_area = (width * height * (case["rho_c"] / 100.0)) / 4.0
        display_radius = min(
            0.075 * min(width, height),
            max(0.022 * min(width, height), 0.16 * _equivalent_bar_diameter(equivalent_bar_area)),
        )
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
        top_radius = min(
            0.075 * min(width, height),
            max(0.022 * min(width, height), 0.16 * _equivalent_bar_diameter(top_bar_area)),
        )
        bottom_radius = min(
            0.075 * min(width, height),
            max(0.022 * min(width, height), 0.16 * _equivalent_bar_diameter(bottom_bar_area)),
        )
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

    # Identical square canvases prevent Streamlit from producing unequal card heights.
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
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
                Circle((bar_x, bar_y), display_radius, facecolor="#b22222", edgecolor="#6f1010", linewidth=1.1, zorder=5)
            )
    else:
        for bar_x, bar_y, radius in bar_positions:
            ax.add_patch(
                Circle((bar_x, bar_y), radius, facecolor="#b22222", edgecolor="#6f1010", linewidth=1.1, zorder=5)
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
    # Fixed margins preserve the same exported canvas for beam and column figures.
    fig.subplots_adjust(left=0.06, right=0.88, bottom=0.17, top=0.88)
    return fig


def render_parameter_controls() -> None:
    st.sidebar.markdown(
        """
        <div class="sidebar-brand">
            <h2>Panel design inputs</h2>
            <p>CLT/X-Lam panel, RC boundary frame and perimeter screw connection.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_names = list(PARAMETER_GROUPS.keys())
    selected_section = st.sidebar.selectbox(
        "Parameter group",
        options=section_names,
        key="active_parameter_group",
        help="Only one group is displayed at a time to keep the control panel compact.",
    )
    parameter_names = PARAMETER_GROUPS[selected_section]
    st.sidebar.markdown(
        f"<div class='sidebar-group-note'><strong>{selected_section}</strong><br>"
        f"Edit {len(parameter_names)} parameters in this group. Select another group above when finished.</div>",
        unsafe_allow_html=True,
    )

    if st.sidebar.button("↺  Reset all parameters", use_container_width=True):
        reset_parameters()

    for name in parameter_names:
        spec = PARAMETER_SPECS[name]
        slider_key, input_key = widget_keys(name)
        st.session_state[slider_key] = st.session_state[name]
        st.session_state[input_key] = st.session_state[name]

        range_text = f"{spec['min']} to {spec['max']}"
        default_text = format_parameter_value(name, spec["default"])
        tooltip_text = (
            f"{spec['description']}<br>"
            f"Range: {range_text}<br>"
            f"Default: {default_text}"
        )
        st.sidebar.markdown(
            (
                "<div class='parameter-label'>"
                f"<span class='label-text'>{get_label_html(name, include_unit=True)}</span>"
                "<span class='parameter-help'>?"
                f"<span class='tooltip'>{tooltip_text}</span>"
                "</span>"
                "</div>"
            ),
            unsafe_allow_html=True,
        )

        slider_col, input_col = st.sidebar.columns((4.1, 1.9))
        help_text = (
            f"{spec['description']}\n"
            f"Range: {spec['min']} to {spec['max']}\n"
            f"Default: {spec['default']}"
        )
        with slider_col:
            st.slider(
                name,
                min_value=float(spec["min"]),
                max_value=float(spec["max"]),
                step=float(spec["step"]),
                key=slider_key,
                format=spec["format"],
                label_visibility="collapsed",
                on_change=sync_from_slider,
                args=(name,),
                help=help_text,
            )
        with input_col:
            st.number_input(
                f"{name} input",
                min_value=float(spec["min"]),
                max_value=float(spec["max"]),
                step=float(spec["step"]),
                key=input_key,
                format=spec["format"],
                label_visibility="collapsed",
                on_change=sync_from_input,
                args=(name,),
                help=help_text,
            )


def main() -> None:
    inject_styles()
    initialize_session_state()
    render_parameter_controls()

    values = sanitize_case_inputs({name: st.session_state[name] for name in FEATURE_COLUMNS})
    derived = compute_case_derived_values(values)
    prediction_result = None
    constitutive_curve = None
    load_error = None
    gap_prediction_result = None
    gap_load_error = None

    try:
        load_default_models()
        prediction_result = predict_biella_parameters(values)
        constitutive_curve = build_constitutive_law_points(prediction_result["prediction_row"])
    except Exception as exc:
        load_error = str(exc)

    try:
        load_default_gap_models()
        gap_prediction_result = predict_gap_parameters(values)
    except Exception as exc:
        gap_load_error = str(exc)

    render_app_header()

    try:
        out_of_domain = domain_warnings(values)
    except Exception:
        out_of_domain = []
    if out_of_domain:
        st.warning("Input outside the parameter space of the dataset: the predictions are extrapolations.\n\n- "
                   + "\n- ".join(out_of_domain))

    tab_macro_model, tab_gap_model, tab_single_model, tab_heatmaps = st.tabs(
        ["🏗️  Equivalent panel model", "↔️  Perimeter gap laws", "▶️  Pushover model", "🌡️  Screw-layout heatmaps"]
    )

    with tab_macro_model:
        # Equal columns plus equal Matplotlib canvases keep the two primary figures aligned.
        geometry_col, law_col = st.columns(2, gap="large")

        with geometry_col:
            render_section_heading(
                "Geometry",
                "Panel geometry",
                "CLT infill panel, RC boundary members and screw rows along the full perimeter.",
            )
            geometry_figure = create_geometry_figure(values)
            show_figure(geometry_figure, figsize=(8.4, 5.6))

        with law_col:
            render_section_heading(
                "Prediction",
                "Constitutive law",
                "Predicted nonlinear law of the equivalent strut representing the screwed CLT infill panel.",
            )
            if prediction_result is None or constitutive_curve is None:
                st.error(load_error or "The macro-model prediction is not available.")
            else:
                law_figure = create_constitutive_law_figure(constitutive_curve)
                show_figure(law_figure, figsize=(8.4, 5.6))

        if prediction_result is not None and constitutive_curve is not None:
            render_section_heading("Outputs", "Predicted macro-model parameters")
            render_macro_parameter_cards(prediction_result["prediction_row"])

            download_left, download_right = st.columns(2)
            download_left.download_button(
                "Download predicted parameters",
                data=pd.DataFrame(
                    [
                        {
                            "alpha": prediction_result["prediction_row"]["alpha"],
                            "E_0": prediction_result["prediction_row"]["E_0"],
                            "sigma_eps0": prediction_result["prediction_row"]["sigma_eps0"],
                        }
                    ]
                ).to_csv(index=False).encode("utf-8"),
                file_name="macro_model_parameters.csv",
                mime="text/csv",
                use_container_width=True,
            )
            download_right.download_button(
                "Download constitutive-law points",
                data=constitutive_curve.to_csv(index=False).encode("utf-8"),
                file_name="macro_model_constitutive_law.csv",
                mime="text/csv",
                use_container_width=True,
            )

        details_col, case_col = st.columns((1.22, 0.78), gap="large")

        with details_col:
            render_section_heading(
                "Details",
                "Generated sections",
                "Equivalent reinforced-concrete beam and column cross-sections surrounding the timber panel.",
            )

            # Stack the two section figures vertically so that each drawing has
            # the full available column width and remains aligned with the
            # adjacent case-definition panel.
            beam_section_figure = create_section_figure(values, "beam")
            show_figure(beam_section_figure, figsize=(6.4, 5.2))

            column_section_figure = create_section_figure(values, "column")
            show_figure(column_section_figure, figsize=(6.4, 5.2))

        with case_col:
            render_section_heading(
                "Case definition",
                "Input parameters",
                "Sanitized values used by the prediction pipeline.",
            )
            render_html_table(build_input_table(values))

    with tab_gap_model:
        render_section_heading("Connection response", "Gap model", "Reduced gap model: closure of the beam and column interfaces and required clearance.")
        gap_ctrl = st.columns(3)
        target_drift = gap_ctrl[0].number_input("Target drift δt [%]", min_value=0.2, max_value=3.0, value=2.0, step=0.1)
        margin_mm = gap_ctrl[1].number_input("Margin Δ [mm]", min_value=0.0, max_value=50.0, value=10.0, step=1.0)
        all_closing = gap_ctrl[2].checkbox("Design rule: all beams in closure", value=False)
        if gap_prediction_result is not None:
            try:
                gap_prediction_result = predict_gap_parameters(values, target_drift, margin_mm, all_closing)
            except Exception as exc:
                gap_prediction_result, gap_load_error = None, str(exc)

        if gap_prediction_result is None:
            st.error(gap_load_error or "The gap-model prediction is not available.")
        else:
            beam_col, column_col = st.columns(2, gap="large")

            with beam_col:
                beam_gap_figure = create_gap_figure(
                    gap_prediction_result["beam"]["curve"],
                    gap_prediction_result["beam"]["prediction_row"],
                )
                show_figure(beam_gap_figure)
                render_html_table(build_gap_parameter_table(gap_prediction_result["beam"]["prediction_row"]))

            with column_col:
                column_gap_figure = create_gap_figure(
                    gap_prediction_result["column"]["curve"],
                    gap_prediction_result["column"]["prediction_row"],
                )
                show_figure(column_gap_figure)
                render_html_table(build_gap_parameter_table(gap_prediction_result["column"]["prediction_row"]))

            st.metric("Required clearance G = max(beams, columns)", f"{gap_prediction_result['required_clearance_mm']:.1f} mm")
            st.caption(
                "G = span · max over 0 ≤ δ ≤ δt of the predicted closure + Δ (span = L for beams, H for columns). "
                "On the test set, with Δ = 10 mm at 3 % drift, the beam closure is covered in 99.9 % of cases with the regime "
                "routing and in 100 % with the 'all beams in closure' rule; the column closure in about 91 %. "
                "The closure is transferred through the screws: beyond about 11 mm the screw law is past its peak and beyond "
                "36–40 mm it carries no normal force. The high-fidelity model used a 20 mm clearance without contact; with that "
                "clearance contact would occur at about 1.3–1.7 % drift, beyond which the macro-model response is not valid for that gap."
            )

            gap_download_left, gap_download_right = st.columns(2)
            gap_download_left.download_button(
                "Download gap parameters",
                data=build_gap_parameter_export(gap_prediction_result).to_csv(index=False).encode("utf-8"),
                file_name="gap_model_parameters.csv",
                mime="text/csv",
                use_container_width=True,
            )
            gap_download_right.download_button(
                "Download gap curves",
                data=build_gap_curve_export(gap_prediction_result).to_csv(index=False).encode("utf-8"),
                file_name="gap_model_curves.csv",
                mime="text/csv",
                use_container_width=True,
            )

    with tab_single_model:
        render_section_heading(
            "OpenSees workflow",
            "Single model execution",
            "Assemble the equivalent model, run a pushover analysis and inspect the force-displacement response.",
        )

        if prediction_result is None:
            st.warning("A valid macro-model prediction is required before running the single model.")
        else:
            if st.button("Run OpenSees analysis", type="primary", use_container_width=True):
                with st.spinner("Running OpenSees analysis..."):
                    try:
                        single_model_result = run_single_pushover(values, prediction_result["prediction_row"])
                    except Exception as exc:
                        st.error(str(exc))
                    else:
                        curve_figure = create_force_displacement_figure(single_model_result["force_disp"])
                        plot_left, plot_center, plot_right = st.columns((0.18, 0.64, 0.18))
                        with plot_center:
                            show_figure(curve_figure)

                        lower_left, lower_right = st.columns((1.0, 1.0))
                        with lower_left:
                            st.dataframe(
                                single_model_result["summary_df"],
                                hide_index=True,
                                use_container_width=True,
                            )
                        with lower_right:
                            st.dataframe(
                                single_model_result["curve_df"].head(20),
                                hide_index=True,
                                use_container_width=True,
                            )

                        st.download_button(
                            "Download pushover curve",
                            data=single_model_result["curve_df"].to_csv(index=False).encode("utf-8"),
                            file_name="single_model_pushover.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )

    with tab_heatmaps:
        render_section_heading(
            "Parametric design",
            "Design heatmaps",
            "Geometry, materials and loads stay fixed while beam and column screw layouts are varied.",
        )

        controls_left, controls_right = st.columns(2)
        with controls_left:
            n_sb_min = st.number_input(
                "n_sb min",
                min_value=5,
                max_value=120,
                value=max(5, derived["n_sb"] - 5),
                step=1,
            )
            n_sb_max = st.number_input(
                "n_sb max",
                min_value=5,
                max_value=120,
                value=min(120, derived["n_sb"] + 5),
                step=1,
            )
        with controls_right:
            n_sc_min = st.number_input(
                "n_sc min",
                min_value=5,
                max_value=120,
                value=max(5, derived["n_sc"] - 5),
                step=1,
            )
            n_sc_max = st.number_input(
                "n_sc max",
                min_value=5,
                max_value=120,
                value=min(120, derived["n_sc"] + 5),
                step=1,
            )

        metric_column = st.selectbox(
            "Mapped quantity",
            options=["alpha", "E_0", "sigma_eps0", "alpha_cluster", "alpha_lda_score"],
            format_func=get_label,
        )

        if n_sb_min > n_sb_max or n_sc_min > n_sc_max:
            st.error("The selected grid bounds are not valid.")
        elif prediction_result is None:
            st.warning("The heatmaps require the macro-models to be loaded correctly.")
        else:
            n_sb_values = list(range(int(n_sb_min), int(n_sb_max) + 1))
            n_sc_values = list(range(int(n_sc_min), int(n_sc_max) + 1))

            try:
                grid_df = build_project_grid(values, n_sb_values, n_sc_values)
                prediction_grid = predict_biella_grid(grid_df)
            except Exception as exc:
                st.error(f"Unable to build the heatmaps: {exc}")
            else:
                highlight_row = {
                    "n_sb": derived["n_sb"],
                    "n_sc": derived["n_sc"],
                    "s_sb": values["s_sb"],
                    "s_sc": values["s_sc"],
                }

                left_map, right_map = st.columns(2)
                with left_map:
                    st.markdown("**Screw count grid**")
                    heatmap_counts = create_heatmap_figure(
                        prediction_grid,
                        value_column=metric_column,
                        x_column="n_sb",
                        y_column="n_sc",
                        highlight_row=highlight_row,
                    )
                    show_figure(heatmap_counts)

                with right_map:
                    st.markdown("**Screw spacing grid**")
                    heatmap_spacing = create_heatmap_figure(
                        prediction_grid,
                        value_column=metric_column,
                        x_column="s_sb",
                        y_column="s_sc",
                        highlight_row=highlight_row,
                    )
                    show_figure(heatmap_spacing)

                st.dataframe(
                    prediction_grid[
                        [
                            "n_sb",
                            "n_sc",
                            "s_sb",
                            "s_sc",
                            "alpha",
                            "E_0",
                            "sigma_eps0",
                            "alpha_cluster",
                            "alpha_lda_score",
                        ]
                    ],
                    hide_index=True,
                    use_container_width=True,
                )

                st.download_button(
                    "Download predicted grid",
                    data=prediction_grid.to_csv(index=False).encode("utf-8"),
                    file_name="macro_model_heatmaps_grid.csv",
                    mime="text/csv",
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
