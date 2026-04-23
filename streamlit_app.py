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
    )
    from GUI.gap_model_core import (
        build_gap_curve_export,
        build_gap_parameter_export,
        create_gap_figure,
        get_gap_label_html,
        load_gap_models,
        predict_gap_parameters,
    )


st.set_page_config(page_title="Equivalent Macro-model Predictor", layout="wide")


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
        }

        .parameter-label {
            font-size: 0.96rem;
            font-weight: 600;
            color: #1b1b1b;
            margin: 0.45rem 0 0.15rem 0;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
        }

        .parameter-label .label-text {
            flex: 1;
        }

        .parameter-label .unit {
            color: #5d6670;
            font-weight: 500;
            margin-left: 0.2rem;
        }

        .parameter-help {
            position: relative;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 1.1rem;
            height: 1.1rem;
            border-radius: 999px;
            background: #dde7ef;
            color: #415261;
            font-size: 0.78rem;
            font-weight: 700;
            cursor: help;
            flex-shrink: 0;
        }

        .parameter-help .tooltip {
            visibility: hidden;
            opacity: 0;
            transition: opacity 0.15s ease;
            position: absolute;
            right: 1.4rem;
            top: 50%;
            transform: translateY(-50%);
            width: 14rem;
            background: #22313f;
            color: #ffffff;
            padding: 0.55rem 0.65rem;
            border-radius: 0.55rem;
            font-size: 0.78rem;
            line-height: 1.35;
            z-index: 50;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.16);
            text-align: left;
        }

        .parameter-help:hover .tooltip {
            visibility: visible;
            opacity: 1;
        }

        .macro-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.95rem;
            margin-top: 0.25rem;
        }

        .macro-table th {
            text-align: left;
            padding: 0.6rem 0.8rem;
            background: #eff3f6;
            border-bottom: 1px solid #d7e0e7;
        }

        .macro-table td {
            padding: 0.58rem 0.8rem;
            border-bottom: 1px solid #ebf0f4;
        }

        .macro-table td:last-child,
        .macro-table th:last-child {
            text-align: right;
            white-space: nowrap;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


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


def build_gap_parameter_table(prediction_row: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Parameter": get_gap_label_html("knee", include_unit=True), "Value": f"{float(prediction_row['knee']):.4f}"},
            {"Parameter": get_gap_label_html("m1", include_unit=True), "Value": f"{float(prediction_row['m1']):.4f}"},
            {"Parameter": get_gap_label_html("m2", include_unit=True), "Value": f"{float(prediction_row['m2']):.4f}"},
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
    fig.tight_layout()
    return fig


def render_parameter_controls() -> None:
    if st.sidebar.button("Reset parameters", use_container_width=True):
        reset_parameters()

    for section_name, parameter_names in PARAMETER_GROUPS.items():
        with st.sidebar.expander(section_name, expanded=True):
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
                st.markdown(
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

                slider_col, input_col = st.columns((4.2, 1.8))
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

    st.title("Equivalent Macro-model Predictor")

    tab_macro_model, tab_gap_model, tab_single_model, tab_heatmaps = st.tabs(
        ["Macro-model", "Gap model", "Single model", "Design heatmaps"]
    )

    with tab_macro_model:
        left_col, right_col = st.columns((1.08, 1.0), gap="large")

        with left_col:
            st.subheader("Panel geometry")
            geometry_figure = create_geometry_figure(values)
            st.pyplot(geometry_figure, use_container_width=True)
            plt.close(geometry_figure)

            st.subheader("Generated sections")
            section_col_1, section_col_2 = st.columns(2)
            with section_col_1:
                beam_section_figure = create_section_figure(values, "beam")
                st.pyplot(beam_section_figure, use_container_width=True)
                plt.close(beam_section_figure)
            with section_col_2:
                column_section_figure = create_section_figure(values, "column")
                st.pyplot(column_section_figure, use_container_width=True)
                plt.close(column_section_figure)

            st.subheader("Input parameters")
            render_html_table(build_input_table(values))

        with right_col:
            st.subheader("Constitutive law")
            if prediction_result is None or constitutive_curve is None:
                st.error(load_error or "The macro-model prediction is not available.")
            else:
                law_figure = create_constitutive_law_figure(constitutive_curve)
                st.pyplot(law_figure, use_container_width=True)
                plt.close(law_figure)

                st.subheader("Predicted macro-model parameters")
                render_html_table(build_macro_model_table(prediction_result["prediction_row"]))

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

    with tab_gap_model:
        st.subheader("Gap model")
        st.caption("This section predicts the bilinear gap model for the beam and the column.")

        if gap_prediction_result is None:
            st.error(gap_load_error or "The gap-model prediction is not available.")
        else:
            beam_col, column_col = st.columns(2, gap="large")

            with beam_col:
                beam_gap_figure = create_gap_figure(
                    gap_prediction_result["beam"]["curve"],
                    gap_prediction_result["beam"]["prediction_row"],
                )
                st.pyplot(beam_gap_figure, use_container_width=True)
                plt.close(beam_gap_figure)
                render_html_table(build_gap_parameter_table(gap_prediction_result["beam"]["prediction_row"]))

            with column_col:
                column_gap_figure = create_gap_figure(
                    gap_prediction_result["column"]["curve"],
                    gap_prediction_result["column"]["prediction_row"],
                )
                st.pyplot(column_gap_figure, use_container_width=True)
                plt.close(column_gap_figure)
                render_html_table(build_gap_parameter_table(gap_prediction_result["column"]["prediction_row"]))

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
        st.subheader("Single model execution")
        st.caption(
            "This section assembles the equivalent macro-model, runs the OpenSees pushover analysis, "
            "and returns the force-displacement response."
        )

        if prediction_result is None:
            st.warning("A valid macro-model prediction is required before running the single model.")
        else:
            if st.button("Run single model", use_container_width=True):
                with st.spinner("Running OpenSees analysis..."):
                    try:
                        single_model_result = run_single_pushover(values, prediction_result["prediction_row"])
                    except Exception as exc:
                        st.error(str(exc))
                    else:
                        curve_figure = create_force_displacement_figure(single_model_result["force_disp"])
                        plot_left, plot_center, plot_right = st.columns((0.18, 0.64, 0.18))
                        with plot_center:
                            st.pyplot(curve_figure, use_container_width=True)
                        plt.close(curve_figure)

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
        st.subheader("Design heatmaps")
        st.caption(
            "The grid keeps geometry, materials, and loads fixed and varies only the number of screws "
            "in the beam and the column."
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
            x_mode = st.selectbox("X-axis variable", options=["n_sb", "s_sb"], format_func=get_label)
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
            y_mode = st.selectbox("Y-axis variable", options=["n_sc", "s_sc"], format_func=get_label)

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
                    heatmap_counts = create_heatmap_figure(
                        prediction_grid,
                        value_column=metric_column,
                        x_column="n_sb",
                        y_column="n_sc",
                        highlight_row=highlight_row,
                    )
                    st.pyplot(heatmap_counts, use_container_width=True)
                    plt.close(heatmap_counts)

                with right_map:
                    heatmap_project = create_heatmap_figure(
                        prediction_grid,
                        value_column=metric_column,
                        x_column=x_mode,
                        y_column=y_mode,
                        highlight_row=highlight_row,
                    )
                    st.pyplot(heatmap_project, use_container_width=True)
                    plt.close(heatmap_project)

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
