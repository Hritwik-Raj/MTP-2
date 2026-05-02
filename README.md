# RockPredict — Geomechanical Surrogate Web Platform

A public web application to predict rock mass geomechanical properties (UCS, Young's Modulus, Cohesion, Friction Angle) from Discrete Fracture Network (DFN) parameters using a CatBoost ML model trained on 540 PFC2D simulations.

## Live Demo
[Click here to try the live app](https://your-app-url.streamlit.app)

## Features
- **Instant Predictions:** Get UCS, Em, C, and Phi in milliseconds instead of running hours-long PFC2D simulations.
- **Reliability Metrics:** Every prediction is accompanied by cross-validated accuracy scores so mining engineers know exactly how much to trust the output.
- **Safety Warnings:** The app automatically detects chaotic joint regimes and warns the engineer to apply a higher Factor of Safety.
- **Future-Proof:** Simply swap the model files in the `models/` folder and redeploy — no code changes needed.

## How to Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## How to Deploy (Free Public URL)

1. Create a [GitHub](https://github.com/) repository and upload these files:
   - `app.py`
   - `requirements.txt`
   - `models/` folder (with `.pkl` and `.json` files)
2. Go to [Streamlit Community Cloud](https://share.streamlit.io/) and log in with GitHub.
3. Click **"New App"** → select your repo → set Main file to `app.py` → click **"Deploy"**.
4. Your public URL will be ready in ~2 minutes!

## Updating the Model
When you obtain a new dataset with more data points or additional input columns:
1. Update and run `final_pipeline_v8.py` locally.
2. Replace `final_models_v8.pkl` and `model_metadata_v8.json` in the `models/` folder.
3. Push to GitHub — the live app updates automatically.

## Model Architecture (V8)
- **Algorithm:** CatBoost with native categorical handling for Rock Strength
- **Data Augmentation:** 5x Gaussian Jittering on continuous inputs
- **Target Transform:** log1p on skewed targets (UCS, Cohesion)
- **Features:** 16 physics-informed features including Persistence, RockBridge, and interaction terms
- **Validation:** 5-Fold Cross-Validation

## Current Accuracy (V8)
| Property | R² Score |
| :--- | :---: |
| UCS (MPa) | ~0.79 |
| Em (GPa) | ~0.50 |
| Cohesion (MPa) | ~0.78 |
| Friction Angle (°) | ~0.80 |
