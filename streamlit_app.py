from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

try:
    from biella_model_core import (
        DEFAULT_MODEL_PATHS,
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
        format_case_table,
        format_prediction_table,
        get_label,
        load_ml_models,
        predict_biella_grid,
        predict_biella_parameters,
        run_single_pushover,
        sanitize_case_inputs,
    )
except ModuleNotFoundError:
    from GUI.biella_model_core import (
        DEFAULT_MODEL_PATHS,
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
        format_case_table,
        format_prediction_table,
        get_label,
        load_ml_models,
        predict_biella_grid,
        predict_biella_parameters,
        run_single_pushover,
        sanitize_case_inputs,
    )


st.set_page_config(page_title="Equivalent-model Predictor", layout="wide")
UI_BUILD_TAG = "ui-arrows-v3"


def initialize_session_state() -> None:
    for name, value in default_feature_values().items():
        st.session_state.setdefault(name, value)


def reset_parameters() -> None:
    for name, value in default_feature_values().items():
        st.session_state[name] = value


@st.cache_resource(show_spinner=False)
def load_default_models() -> object:
    return load_ml_models()


def render_parameter_controls() -> None:
    st.sidebar.header("Biella Models")
    if st.sidebar.button("Reset all parameters", use_container_width=True):
        reset_parameters()

    st.sidebar.caption("Default model files:")
    for name, path in DEFAULT_MODEL_PATHS.items():
        try:
            display_path = path.relative_to(path.parents[2])
        except Exception:
            display_path = path.name
        st.sidebar.code(f"{name}: {display_path}")
    st.sidebar.divider()
    st.sidebar.header("Parameters")
    st.sidebar.caption("These are the same 16 input variables used by the new PyCaret workflow.")

    for section, parameter_names in PARAMETER_GROUPS.items():
        with st.sidebar.expander(section, expanded=True):
            for name in parameter_names:
                spec = PARAMETER_SPECS[name]
                help_text = (
                    f"{spec['description']}\n"
                    f"Range: {spec['min']} to {spec['max']}\n"
                    f"Default: {spec['default']}"
                )

                st.slider(
                    spec["label"],
                    min_value=float(spec["min"]),
                    max_value=float(spec["max"]),
                    value=float(st.session_state[name]),
                    step=float(spec["step"]),
                    format=spec["format"],
                    key=name,
                    help=help_text,
                )


def format_table(dataframe):
    formatted = dataframe.copy()
    if "Value" in formatted.columns:
        formatted["Value"] = formatted["Value"].map(lambda value: round(float(value), 4))
    return formatted


def main() -> None:
    initialize_session_state()
    render_parameter_controls()

    values = sanitize_case_inputs({name: st.session_state[name] for name in FEATURE_COLUMNS})
    derived = compute_case_derived_values(values)
    prediction_result = None
    constitutive_curve = None
    load_error = None

    try:
        load_default_models()
        prediction_result = predict_biella_parameters(values)
        constitutive_curve = build_constitutive_law_points(prediction_result["prediction_row"])
        model_status = "Biella regression models loaded correctly."
    except Exception as exc:
        load_error = str(exc)
        model_status = load_error

    st.title("Biella Constitutive Law Predictor")
    st.caption(
        "Streamlit app aligned with the new PyCaret-based workflow: constitutive-law prediction, "
        "single OpenSees run, and project heatmaps."
    )
    st.caption(f"Build: {UI_BUILD_TAG}")

    status_container = st.container()
    if load_error is None:
        status_container.success(model_status)
    else:
        status_container.error(model_status)
        status_container.info(
            "To enable the ML predictions, make sure the app environment includes the model "
            "dependencies used by the PyCaret export."
        )

    metric_columns = st.columns(4)
    metric_columns[0].metric("n_sb", f"{derived['n_sb']}")
    metric_columns[1].metric("n_sc", f"{derived['n_sc']}")
    metric_columns[2].metric("N_tot", f"{derived['N_tot']}")
    metric_columns[3].metric("N [kN]", f"{derived['N']:.2f}")

    tab_prediction, tab_single_model, tab_heatmaps = st.tabs(
        ["Legame Costitutivo", "Singolo Modello", "Heatmap di Progetto"]
    )

    with tab_prediction:
        top_left, top_right = st.columns((1.05, 1.0))

        with top_left:
            st.subheader("Geometria del Caso")
            geometry_figure = create_geometry_figure(values)
            st.pyplot(geometry_figure, use_container_width=True)
            plt.close(geometry_figure)

            st.subheader("Input Correnti")
            st.dataframe(format_table(format_case_table(values)), hide_index=True, use_container_width=True)

        with top_right:
            st.subheader("Parametri Predetti")
            if prediction_result is None or constitutive_curve is None:
                st.warning("La previsione del legame costitutivo non e` disponibile.")
            else:
                st.dataframe(
                    format_table(format_prediction_table(prediction_result["prediction_row"])),
                    hide_index=True,
                    use_container_width=True,
                )

                law_figure = create_constitutive_law_figure(constitutive_curve)
                st.pyplot(law_figure, use_container_width=True)
                plt.close(law_figure)

                download_columns = st.columns(2)
                download_columns[0].download_button(
                    "Scarica parametri predetti",
                    data=pd.DataFrame([prediction_result["prediction_row"]]).to_csv(index=False).encode("utf-8"),
                    file_name="biella_prediction.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                download_columns[1].download_button(
                    "Scarica punti del legame",
                    data=constitutive_curve.to_csv(index=False).encode("utf-8"),
                    file_name="biella_constitutive_curve.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

    with tab_single_model:
        st.subheader("Esecuzione del Singolo Caso OpenSees")
        st.caption(
            "Questa sezione usa `biella_evaluator_opensees.py` per creare la biella equivalente, "
            "lanciare il pushover e restituire la curva forza-spostamento."
        )

        if prediction_result is None:
            st.warning("Prima serve una previsione valida dei parametri alpha, E_0 e sigma_eps0.")
        else:
            if st.button("Esegui il modello singolo", use_container_width=True):
                with st.spinner("Esecuzione OpenSees in corso..."):
                    try:
                        single_model_result = run_single_pushover(values, prediction_result["prediction_row"])
                    except Exception as exc:
                        st.error(str(exc))
                    else:
                        curve_figure = create_force_displacement_figure(single_model_result["force_disp"])
                        st.pyplot(curve_figure, use_container_width=True)
                        plt.close(curve_figure)

                        lower_left, lower_right = st.columns((1.0, 1.0))
                        with lower_left:
                            st.dataframe(
                                format_table(single_model_result["summary_df"]),
                                hide_index=True,
                                use_container_width=True,
                            )
                        with lower_right:
                            st.dataframe(
                                format_table(single_model_result["curve_df"].head(20)),
                                hide_index=True,
                                use_container_width=True,
                            )

                        st.download_button(
                            "Scarica curva pushover",
                            data=single_model_result["curve_df"].to_csv(index=False).encode("utf-8"),
                            file_name="single_case_pushover.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )

    with tab_heatmaps:
        st.subheader("Heatmap di Progetto")
        st.caption(
            "La griglia mantiene fissi geometria, materiali e carichi del caso corrente, "
            "e varia solo il numero di viti in trave e colonna."
        )

        controls_left, controls_right = st.columns(2)
        with controls_left:
            n_sb_min = st.number_input("n_sb min", min_value=5, max_value=120, value=max(5, derived["n_sb"] - 5), step=1)
            n_sb_max = st.number_input("n_sb max", min_value=5, max_value=120, value=min(120, derived["n_sb"] + 5), step=1)
            x_mode = st.selectbox("Asse x", options=["n_sb", "s_sb"], index=0)
        with controls_right:
            n_sc_min = st.number_input("n_sc min", min_value=5, max_value=120, value=max(5, derived["n_sc"] - 5), step=1)
            n_sc_max = st.number_input("n_sc max", min_value=5, max_value=120, value=min(120, derived["n_sc"] + 5), step=1)
            y_mode = st.selectbox("Asse y", options=["n_sc", "s_sc"], index=0)

        metric_column = st.selectbox(
            "Grandezza da mappare",
            options=["alpha", "E_0", "sigma_eps0", "alpha_cluster", "alpha_lda_score"],
            format_func=get_label,
        )

        if n_sb_min > n_sb_max or n_sc_min > n_sc_max:
            st.error("Gli estremi della griglia non sono validi.")
        elif prediction_result is None:
            st.warning("Le heatmap richiedono prima il caricamento corretto dei modelli ML.")
        else:
            n_sb_values = list(range(int(n_sb_min), int(n_sb_max) + 1))
            n_sc_values = list(range(int(n_sc_min), int(n_sc_max) + 1))

            try:
                grid_df = build_project_grid(values, n_sb_values, n_sc_values)
                prediction_grid = predict_biella_grid(grid_df)
            except Exception as exc:
                st.error(f"Impossibile costruire la heatmap: {exc}")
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
                    format_table(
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
                        ]
                    ),
                    hide_index=True,
                    use_container_width=True,
                )

                st.download_button(
                    "Scarica griglia predetta",
                    data=prediction_grid.to_csv(index=False).encode("utf-8"),
                    file_name="project_heatmap_grid.csv",
                    mime="text/csv",
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
