# ⚡ Gas Turbine Performance & Emission Predictor

A real-time machine learning dashboard for predicting gas turbine **Turbine Energy Yield (TEY)**, **Carbon Monoxide (CO)**, and **Nitrogen Oxides (NOX)** emissions.

Built for **CL653 — Applications of AI and ML for Chemical Engineering**, IIT Guwahati.  
**Student:** Sundaram Pandey | **Roll No:** 230107082

---

## 🚀 Live App

👉 **[Open the Dashboard](YOUR_STREAMLIT_URL_HERE)**

---

## 📊 Features

- 🎛️ **Interactive sliders** for all 8 input parameters with real operational ranges
- ⚡ **Instant predictions** for TEY, CO, and NOX simultaneously
- 🌡️ **Gauge charts** with emission safety status indicators
- 📈 **Sensitivity analysis** — see how each parameter affects all outputs
- 🔍 **Feature importance** visualization for all three targets
- 🏆 **Model performance** comparison table

---

## 🤖 Model

| Target | Model | R² Score |
|--------|-------|----------|
| TEY (MWh) | Random Forest | **0.9982** |
| CO (mg/m³) | Random Forest | **0.8222** |
| NOX (mg/m³) | Random Forest | **0.8697** |

- **Dataset:** UCI Gas Turbine CO and NOx Emission Data Set (35,997 observations)
- **Algorithm:** Random Forest Regressor with feature engineering and RFE feature selection
- **Features:** 10 features per target including 6 engineered interaction/polynomial features

---

## 🛠️ Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/gas-turbine-ml-app
cd gas-turbine-ml-app
pip install -r requirements.txt
streamlit run app.py
```

---

## 📁 Files

| File | Description |
|------|-------------|
| `app.py` | Main Streamlit application |
| `app_models.pkl` | Trained Random Forest models + scalers |
| `requirements.txt` | Python dependencies |

---

## 📚 References

- UCI ML Repository: Gas Turbine CO and NOx Emission Data Set
- Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.
- Scikit-learn Documentation: https://scikit-learn.org
