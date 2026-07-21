# Streamlit app

1. Install the required packages:
   `pip install -r GUI/requirements.txt`
2. Run the app from the project root:
   `streamlit run GUI/streamlit_app.py`

Notes:
- The app uses the local CatBoost model bundles copied into `models/`.
- The constitutive law is predicted from the same 16 input variables used by `optimize_biella_case.py`.
- The `Singolo Modello` tab uses `biella_evaluator_opensees.py`, so `openseespy`, `opsvis`, and related dependencies must be available.
- Streamlit Community Cloud reads `requirements.txt`, so this repository includes that filename both in the root and inside `GUI`.
- For Streamlit Community Cloud, deploy with Python `3.11` in Advanced settings. The CatBoost stack is not reliable on newer default Python versions such as `3.14`.
- For Linux deployments, the requirements pin `openseespy==3.7.1.2` and `openseespylinux==3.7.1.2`, and `Carlotta_funFINAL.py` now tries both import styles.
