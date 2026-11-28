<p align="center">
  <img src=".github/assets/banner.png" alt="Boston House Price Prediction" width="100%"/>
</p>

<h1 align="center">Boston House Price Prediction</h1>

<p align="center"><i>End-to-end regression pipeline comparing five models, served through a Streamlit app</i></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/License-MIT-16a34a?style=for-the-badge" alt="License"/>
</p>

<p align="center">
  <a href="#-features"><b>Features</b></a> · <a href="#-getting-started"><b>Getting started</b></a> · <a href="https://my-portfolio-main-anwar.vercel.app"><b>Author</b></a>
</p>

---

## 🏠 Overview

An end-to-end machine-learning project that predicts **median house values** on the classic
Boston Housing dataset. It follows the full ML process (data loading, exploratory analysis,
cleaning, feature engineering, model training, evaluation and deployment) and ships the best
model behind an interactive **Streamlit** app.

## ✨ Features

- **Five regression models compared:** Linear, Ridge, Lasso, Random Forest and Gradient Boosting
- **Proper evaluation:** separate train / validation / test splits, scored with MSE, RMSE, MAE and R²
- **Reproducible splits:** saved to `regretion data_set/splits/` with a written summary
- **Deployed model:** the best model and its scaler are saved (`best_model.pkl`, `scaler.pkl`)
- **Interactive app:** enter house features in the sidebar and get an instant price estimate

## 📊 Data

| Split | Samples | Share |
|---|---:|---:|
| Training | 323 | 63.8% |
| Validation | 80 | 15.8% |
| Test | 103 | 20.4% |
| **Total** | **506** | 13 features + target `MEDV` (in $1000s) |

## 🧰 Tech Stack

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Streamlit

## 🚀 Getting Started

```bash
git clone https://github.com/reyan2541/boston-house-price-prediction.git
cd boston-house-price-prediction
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Train and evaluate all models (saves best_model.pkl + scaler.pkl)
python house_price_prediction.py

# 2. Launch the prediction app
streamlit run app.py
```

## 🗂️ Project Structure

```
boston-house-price-prediction/
├── house_price_prediction.py   # full pipeline: EDA → cleaning → features → training → evaluation
├── app.py                      # Streamlit prediction interface
├── prepare_data_splits.py      # creates train / validation / test splits
├── split_data_simple.py        # lightweight split helper
├── inspect_data.py             # quick dataset inspection
├── test_model.py               # sanity checks for the saved model
├── best_model.pkl, scaler.pkl  # trained artefacts
└── regretion data_set/         # boston.csv + saved splits
```

---

## 👤 Author

**Anwar Gashaw Yimam**: AI Engineer & Full-Stack Developer · MSc in Artificial Intelligence, Addis Ababa University

<p>
  <a href="https://my-portfolio-main-anwar.vercel.app"><img src="https://img.shields.io/badge/Portfolio-0f766e?style=for-the-badge&logo=vercel&logoColor=white" alt="Portfolio"/></a>
  <a href="https://www.linkedin.com/in/anwar-gashaw-yimam-518335260/"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn"/></a>
  <a href="https://github.com/reyan2541"><img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"/></a>
</p>

## 📄 License

Released under the [MIT License](LICENSE). If this project helped you, consider giving it a ⭐.
