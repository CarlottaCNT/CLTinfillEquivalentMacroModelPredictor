from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

try:
    from predictive_model_core import (
        DEFAULT_MODEL_PATH,
        ORIGINAL_VAR_NAMES,
        PARAMETER_GROUPS,
        PARAMETER_SPECS,
        clamp_parameter_values,
        compute_derived_values,
        create_force_displacement_figure,
        create_geometry_figure,
        default_parameter_values,
        load_models,
        predict_response,
    )
except ModuleNotFoundError:
    from GUI.predictive_model_core import (
        DEFAULT_MODEL_PATH,
        ORIGINAL_VAR_NAMES,
        PARAMETER_GROUPS,
        PARAMETER_SPECS,
        clamp_parameter_values,
        compute_derived_values,
        create_force_displacement_figure,
        create_geometry_figure,
        default_parameter_values,
        load_models,
        predict_response,
    )


st.set_page_config(page_title="Equivalent-model Predictor", layout="wide")


def initialize_session_state() -> None:
    for name, value in default_parameter_values().items():
        st.session_state.setdefault(name, value)


def reset_parameters() -> None:
    for name, value in default_parameter_values().items():
        st.session_state[name] = value


@st.cache_resource(show_spinner=False)
def load_default_models(model_path: str) -> object:
    return load_models(model_path=model_path)


@st.cache_resource(show_spinner=False)
def load_uploaded_models(file_name: str, model_bytes: bytes) -> object:
    return load_models(model_bytes=model_bytes)


def render_parameter_controls() -> object | None:
    st.sidebar.header("Model")
    uploaded_model = st.sidebar.file_uploader(
        "Optional model upload",
        type=["pkl", "pickle"],
        help="If omitted, the app loads model16Var.pkl from the same folder.",
    )

    if st.sidebar.button("Reset all parameters", use_container_width=True):
        reset_parameters()

    st.sidebar.caption(f"Default model path: `GUI/{DEFAULT_MODEL_PATH.name}`")
    st.sidebar.divider()
    st.sidebar.header("Parameters")
    st.sidebar.caption("The app recalculates automatically when you change a parameter.")

    for section, parameter_names in PARAMETER_GROUPS.items():
        with st.sidebar.expander(section, expanded=True):
            for name in parameter_names:
                spec = PARAMETER_SPECS[name]
                help_text = (
                    f"{spec['description']}\n"
                    f"Range: {spec['min']} to {spec['max']}\n"
                    f"Default: {spec['default']}"
                )

                if spec["type"] == "int":
                    st.slider(
                        spec["label"],
                        min_value=int(spec["min"]),
                        max_value=int(spec["max"]),
                        value=int(st.session_state[name]),
                        step=int(spec["step"]),
                        key=name,
                        help=help_text,
                    )
                else:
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

    return uploaded_model


def try_load_models(uploaded_model: object) -> tuple[object | None, str | None]:
    try:
        if uploaded_model is not None:
            models = load_uploaded_models(uploaded_model.name, uploaded_model.getvalue())
            return models, f"Loaded uploaded model: {uploaded_model.name}"

        models = load_default_models(str(DEFAULT_MODEL_PATH))
        return models, f"Loaded default model: {DEFAULT_MODEL_PATH.name}"
    except Exception as exc:
        return None, str(exc)


def format_table(dataframe):
    formatted = dataframe.copy()
    if "Value" in formatted.columns:
        formatted["Value"] = formatted["Value"].map(lambda value: round(float(value), 4))
    return formatted


def main() -> None:
    initialize_session_state()
    uploaded_model = render_parameter_controls()

    values = clamp_parameter_values({name: st.session_state[name] for name in ORIGINAL_VAR_NAMES})
    derived = compute_derived_values(values)
    models, model_status = try_load_models(uploaded_model)
    prediction_result = None
    prediction_error = None

    if models is not None:
        try:
            prediction_result = predict_response(models, values)
        except Exception as exc:
            prediction_error = str(exc)

    st.title("Equivalent-model Parameter Predictor")
    st.caption(
        "Streamlit version of the original desktop GUI for geometry visualization, "
        "parameter prediction, and force-displacement plotting."
    )

    status_container = st.container()
    if models is not None:
        status_container.success(model_status)
    else:
        status_container.error(model_status)
        status_container.info(
            "The geometry view still works. To enable predictions, install the missing model "
            "dependencies, especially catboost, or upload a compatible pickle."
        )

    metric_columns = st.columns(4)
    metric_columns[0].metric("Hb [mm]", f"{derived['Hb']:.2f}")
    metric_columns[1].metric("Bb [mm]", f"{derived['Bb']:.2f}")
    metric_columns[2].metric("rho_bot [-]", f"{derived['rho_bot']:.4f}")
    metric_columns[3].metric("N [kN]", f"{derived['N']:.2f}")

    top_left, top_right = st.columns((1.1, 1.0))

    with top_left:
        st.subheader("Wall Visualization")
        geometry_figure = create_geometry_figure(values)
        st.pyplot(geometry_figure, use_container_width=True)
        plt.close(geometry_figure)

    with top_right:
        st.subheader("Prediction")
        if models is None:
            st.warning("Predictions are unavailable until the model loads correctly.")
        elif prediction_error is not None:
            st.error(f"Prediction failed: {prediction_error}")
        else:
            curve_figure = create_force_displacement_figure(prediction_result["curve_points"])
            st.pyplot(curve_figure, use_container_width=True)
            plt.close(curve_figure)

            if prediction_result["used_order_fallback"]:
                st.info(
                    "The app mapped K, fy, alpha, fres, and mu using the first five model outputs "
                    "because named keys were not available."
                )
            else:
                source_summary = ", ".join(
                    f"{parameter} <- {source}"
                    for parameter, source in prediction_result["response_parameter_sources"].items()
                )
                st.caption(f"Response parameters used: {source_summary}")

            csv_points = prediction_result["point_results"].to_csv(index=False).encode("utf-8")
            csv_curve = prediction_result["curve_points"].to_csv(index=False).encode("utf-8")
            download_columns = st.columns(2)
            download_columns[0].download_button(
                "Download predicted parameters",
                data=csv_points,
                file_name="predicted_parameters.csv",
                mime="text/csv",
                use_container_width=True,
            )
            download_columns[1].download_button(
                "Download curve points",
                data=csv_curve,
                file_name="force_displacement_curve.csv",
                mime="text/csv",
                use_container_width=True,
            )

    lower_left, lower_right = st.columns((0.9, 1.1))

    with lower_left:
        st.subheader("Derived Values")
        derived_table = format_table(
            pd.DataFrame(
                [
                    ("Hb [mm]", derived["Hb"]),
                    ("Bb [mm]", derived["Bb"]),
                    ("rho_bot [-]", derived["rho_bot"]),
                    ("Jb [mm^4]", derived["Jb"]),
                    ("Jc [mm^4]", derived["Jc"]),
                    ("spacing_screws_col [mm]", derived["spacing_screws_col"]),
                    ("spacing_screws_beam [mm]", derived["spacing_screws_beam"]),
                    ("N [kN]", derived["N"]),
                ],
                columns=["Parameter", "Value"],
            )
        )
        st.dataframe(derived_table, hide_index=True, use_container_width=True)

    with lower_right:
        if prediction_result is None:
            st.subheader("Predicted Parameters")
            if prediction_error is not None:
                st.info("Predicted parameters are unavailable because the current prediction failed.")
            else:
                st.info("Predicted parameters will appear here once the model is available.")
        else:
            tab_points, tab_raw, tab_input = st.tabs(["Predicted Parameters", "Raw Outputs", "Model Input"])

            with tab_points:
                st.dataframe(format_table(prediction_result["point_results"]), hide_index=True, use_container_width=True)

            with tab_raw:
                st.dataframe(format_table(prediction_result["raw_predictions"]), hide_index=True, use_container_width=True)

            with tab_input:
                st.dataframe(prediction_result["model_input"], hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
