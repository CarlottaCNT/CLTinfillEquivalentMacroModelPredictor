# Streamlit app

1. Install the required packages:
   `pip install -r GUI/requirements.txt`
2. Run the app from the project root:
   `streamlit run GUI/streamlit_app.py`

Notes:
- The default model file is `GUI/model16Var.pkl`.
- If model loading fails, make sure `catboost` is installed in the same Python environment used by Streamlit.
- Streamlit Community Cloud reads `requirements.txt`, so this repository includes that filename both in the root and inside `GUI`.
