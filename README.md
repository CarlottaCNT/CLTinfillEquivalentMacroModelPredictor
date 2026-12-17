# Equivalent-strut macro-model for RC frames with CLT infill — interactive tool

Companion software of the paper *A data-driven macromodel for the monotonic in-plane response of
cross-laminated timber infills in reinforced concrete frames* by C. P. Contiguglia, G. Quaranta,
S. Tesfamariam, C. Málaga-Chuquitaype, C. Nuti and C. Demartino.

Web app: https://cltinfillequivalentmacromodelpredictor-hazvalumvwyh8zvln4ryvu.streamlit.app/

The app predicts, from the 16 design variables of a RC frame infilled with a CLT panel:

1. **Equivalent panel model tab** — the constitutive law of the diagonal equivalent strut
   (initial stiffness E0, reference stress σε0, softening slope α).
   E0 and σε0: CatBoost regressors (refitted without early stopping);
   α: one CatBoost regressor per softening regime, the regime being selected by the
   reduced linear discriminant of the paper (d > 0 → α1, d ≤ 0 → α0).
2. **Perimeter gap laws tab** — the closure of the beam and column interfaces versus drift and the
   required clearance G = span · max₀≤δ≤δt [−g(δ)]₊ + Δ (reduced gap model of the paper:
   m1 from CatBoost, regime constants k\* and m2\*, regime from the full discriminant).
   Beam regimes come from a two-component Gaussian mixture on the fitted m2.
   Option "all beams in closure" applies the closing-regime constants to every beam.
3. **Pushover model tab** — runs the macro-model in OpenSeesPy for the selected case.
4. **Screw-layout heatmaps tab** — predictions over a grid of screw spacings.

A warning is shown when the input lies outside the parameter space of the dataset
(5,077 high-fidelity analyses); predictions there are extrapolations.

## Definitions of the inputs
- L, H: distances between column axes and between beam axes [mm].
- s_sb = L / n_sb, s_sc = H / n_sc: nominal screw spacings (n_sb = 25–50, n_sc = 20–50 in the dataset).
- ρ_t, ρ_b: top and bottom longitudinal reinforcement ratios of the beam [%] (ρ_b between ρ_t/3 and ρ_t).
- η: axial load ratio of the columns [%]; q: distributed load on the beam [kN/m].

## Run locally
```
python -m venv .venv
.venv\Scripts\activate            (Windows)   |   source .venv/bin/activate   (Linux/macOS)
pip install -r requirements.txt
streamlit run streamlit_app.py
```
The prediction pipeline was checked against the training code of the paper on 300 dataset configurations
(identical features, predictions and discriminant scores).

## Content
| File | Purpose |
|---|---|
| `streamlit_app.py` | user interface |
| `biella_model_core.py` | features, discriminants, strut-law prediction |
| `gap_model_core.py` | reduced gap model and required clearance |
| `biella_evaluator_opensees.py`, `Carlotta_funFINAL.py` | OpenSeesPy models used by the "Pushover model" tab |
| `models/*.pkl` | trained models (E0, σε0, α0, α1, m1 beams, m1 columns) |

## Citation
See `CITATION.cff`. Archived version on Zenodo: DOI added after the first release.

## License
MIT (see `LICENSE`).
