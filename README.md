# 🏠 House Price Prediction
### AI-Powered Price Estimation using Linear Regression & Random Forest

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?style=for-the-badge&logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red?style=for-the-badge&logo=streamlit)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=for-the-badge)

---

## 🚀 About The Project

An intelligent **House Price Prediction System** that estimates property prices using two Machine Learning models — **Linear Regression** and **Random Forest Regressor**. The system allows users to input house details and neighbourhood, then compares both model predictions with visual insights.

Built as part of my AI/ML learning journey — this project demonstrates regression modelling, feature engineering, model comparison, and interactive web deployment using Streamlit.

---

## 🌐 Web Interface Features

| Feature | Description |
|---|---|
| 📍 **Neighbourhood Filter** | Select from 25 real neighbourhoods with average price display |
| 🤖 **Model Comparison** | Side-by-side prediction from Linear Regression & Random Forest |
| 🏷️ **Price Category Label** | Affordable / Mid Range / Premium classification |
| 🏘️ **Similar Houses Chart** | Scatter plot of real houses in selected neighbourhood |
| 📊 **Area Statistics** | Min, Max, and total houses in neighbourhood |
| 💰 **INR Conversion** | Prices displayed in Indian Rupees (₹) with USD reference |

---

## ⚙️ How It Works

```
User Selects Neighbourhood + Enters House Details
                    ↓
         Feature Engineering & Input Processing
                    ↓
    ┌───────────────────────────────────┐
    │   Linear Regression  |  Random Forest  │
    └───────────────────────────────────┘
                    ↓
         Price Prediction in ₹ (INR)
                    ↓
    Price Category + Model Comparison Chart
                    ↓
      Similar Houses in Neighbourhood Chart
```

---

## 🧠 Machine Learning Models

| Model | Type | Strengths |
|---|---|---|
| **Linear Regression** | Regression | Fast, interpretable baseline model |
| **Random Forest** | Ensemble Regression | Higher accuracy, handles non-linear data |

### Model Evaluation Metrics

| Metric | Description |
|---|---|
| **R² Score** | How well model explains variance in prices |
| **MAE** | Mean Absolute Error — average prediction error |
| **RMSE** | Root Mean Square Error — penalizes large errors |

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| **Language** | Python 3.11 |
| **Machine Learning** | Scikit-learn, Linear Regression, Random Forest |
| **Data Processing** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Web Framework** | Streamlit |
| **Model Saving** | Joblib |
| **IDE** | VS Code |

---

## 📁 Project Structure

```
House_Price_Prediction/
│
├── dataset/
│   └── train.csv                  # Kaggle House Prices dataset (1460 rows, 81 features)
│
├── model/
│   ├── house_model.pkl            # Trained Random Forest model
│   ├── feature_columns.pkl        # Saved feature column names
│   └── label_encoders.pkl         # Saved label encoders
│
├── env/                           # Virtual environment
│
├── app.py                         # Streamlit web application (improved)
├── house_price.py                 # Model training & evaluation script
├── save_model.py                  # Model saving script
├── chart1_price_distribution.png  # Sale price distribution chart
├── chart2_correlation_heatmap.png # Feature correlation heatmap
├── chart3_model_comparison.png    # Model R² comparison chart
├── chart4_actual_vs_predicted.png # Actual vs Predicted chart
├── chart5_feature_importance.png  # Top 10 feature importance chart
└── README.md
```

---

## 📊 Dataset

- **Source:** Kaggle — House Prices: Advanced Regression Techniques
- **Total Records:** 1,460 houses
- **Total Features:** 81 (MSSubClass, LotArea, OverallQual, GrLivArea, SalePrice, etc.)
- **Target Variable:** SalePrice (House Sale Price in USD)
- **Neighbourhoods:** 25 unique neighbourhoods

---

## 📈 Results

| Model | R² Score | MAE | RMSE |
|---|---|---|---|
| **Linear Regression** | ~0.85 | ~$24,000 | ~$38,000 |
| **Random Forest** | ~0.89 | ~$18,000 | ~$28,000 |

✅ **Random Forest outperforms Linear Regression** — selected as the primary prediction model.

---

## 🏷️ Price Categories

| Category | Price Range (INR) | Label |
|---|---|---|
| 🟢 **Affordable** | Below ₹50 Lakhs | Great value for money |
| 🟡 **Mid Range** | ₹50 Lakhs – ₹1 Crore | Good investment choice |
| 🔴 **Premium** | Above ₹1 Crore | Luxury property |

---

## 🚀 How To Run

### Step 1 — Clone the Repository
```bash
git clone https://github.com/BhavyasriInnamuri/House-Price-Prediction.git
cd House-Price-Prediction
```

### Step 2 — Create Virtual Environment
```bash
python -m venv env
.\env\Scripts\activate        # Windows
source env/bin/activate       # Mac/Linux
```

### Step 3 — Install Dependencies
```bash
python -m pip install pandas numpy scikit-learn matplotlib seaborn streamlit joblib
```

### Step 4 — Download Dataset
- Go to [Kaggle House Prices Dataset](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
- Download `train.csv` and place it inside `dataset/` folder

### Step 5 — Train & Save Model
```bash
python house_price.py     # Train and evaluate model
python save_model.py      # Save model to disk
```

### Step 6 — Launch Web App
```bash
streamlit run app.py
```

Open browser at: **http://localhost:8501**

---

## 🎯 Key Features

- ✅ Two ML models trained and compared (Linear Regression vs Random Forest)
- ✅ Neighbourhood-based price filtering with average price display
- ✅ Price prediction in Indian Rupees (₹) with USD reference
- ✅ Price category classification (Affordable / Mid Range / Premium)
- ✅ Interactive scatter plot of similar houses in selected neighbourhood
- ✅ Area statistics — Min, Max, and total houses per neighbourhood
- ✅ Model comparison bar chart with both predictions
- ✅ Top 10 feature importance visualization
- ✅ 5 detailed analysis charts generated automatically
- ✅ Model saved and loaded using Joblib for fast predictions

---

## 📊 Charts Generated

| Chart | Description |
|---|---|
| `chart1_price_distribution.png` | Distribution of house sale prices |
| `chart2_correlation_heatmap.png` | Top feature correlations with SalePrice |
| `chart3_model_comparison.png` | R² score comparison between models |
| `chart4_actual_vs_predicted.png` | Actual vs Predicted prices scatter plot |
| `chart5_feature_importance.png` | Top 10 important features by Random Forest |

---

## 👩‍💻 Author

**Bhavyasri Innamuri**

B.Tech – Artificial Intelligence & Machine Learning (2024–2028)

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?style=flat&logo=linkedin)](https://www.linkedin.com/in/bhavyasri-innamuri-213586354)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?style=flat&logo=github)](https://github.com/BhavyasriInnamuri)

---

## 📜 License

This project is open source and available for educational purposes.

---

⭐ If you found this project helpful, please give it a star!