# =====================================================
#   HOUSE PRICE PREDICTION
#   Linear Regression vs Random Forest
#   By: Bhavyasri Innamuri
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

# ── STEP 1: Load Dataset ──────────────────────────
print("Loading dataset...")
df = pd.read_csv('dataset/train.csv')
print(f"Dataset Shape: {df.shape}")
print(f"\nFirst 5 rows:\n{df.head()}")

# ── STEP 2: Basic EDA ─────────────────────────────
print("\n--- Basic EDA ---")
print(f"Total Houses: {len(df)}")
print(f"Total Features: {df.shape[1]}")
print(f"\nMissing Values (top 10):")
print(df.isnull().sum().sort_values(ascending=False).head(10))

# Sale Price Distribution
plt.figure(figsize=(9, 5))
sns.histplot(data=df, x='SalePrice', kde=True, color='#2E75B6', bins=40)
plt.title('House Sale Price Distribution',
          fontsize=15, fontweight='bold')
plt.xlabel('Sale Price ($)')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('chart1_price_distribution.png', dpi=150)
plt.show()
print("Chart 1 saved!")

# Top features correlation
plt.figure(figsize=(10, 8))
numeric_df = df.select_dtypes(include=[np.number])
top_corr = numeric_df.corr()['SalePrice'].abs()\
           .sort_values(ascending=False).head(11).index
sns.heatmap(numeric_df[top_corr].corr(),
            annot=True, fmt='.2f', cmap='Blues')
plt.title('Top Feature Correlations with Sale Price',
          fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('chart2_correlation_heatmap.png', dpi=150)
plt.show()
print("Chart 2 saved!")

# ── STEP 3: Preprocessing ─────────────────────────
print("\n--- Preprocessing ---")

# Drop columns with too many missing values
df.drop(columns=['Alley', 'PoolQC', 'Fence',
                 'MiscFeature', 'FireplaceQu'], inplace=True)

# Fill missing numeric values with median
num_cols = df.select_dtypes(include=[np.number]).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

# Encode categorical columns
cat_cols = df.select_dtypes(include=['object']).columns
le = LabelEncoder()
for col in cat_cols:
    # ensure the transformed result is a pandas Series with the original index
    transformed = le.fit_transform(df[col].astype(str))
    df[col] = pd.Series(transformed, index=df.index)

print(f"After preprocessing shape: {df.shape}")

# ── STEP 4: Features & Target ─────────────────────
X = df.drop(columns=['SalePrice', 'Id'])
y = df['SalePrice']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

print(f"Training samples : {X_train.shape[0]}")
print(f"Testing samples  : {X_test.shape[0]}")

# ── STEP 5: Linear Regression ─────────────────────
print("\n--- Training Linear Regression ---")
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

lr_r2   = r2_score(y_test, lr_pred)
lr_mae  = mean_absolute_error(y_test, lr_pred)
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))

print(f"R² Score : {lr_r2:.4f}")
print(f"MAE      : ${lr_mae:,.2f}")
print(f"RMSE     : ${lr_rmse:,.2f}")

# ── STEP 6: Random Forest ─────────────────────────
print("\n--- Training Random Forest ---")
rf = RandomForestRegressor(n_estimators=100,
                            random_state=42,
                            n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

rf_r2   = r2_score(y_test, rf_pred)
rf_mae  = mean_absolute_error(y_test, rf_pred)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))

print(f"R² Score : {rf_r2:.4f}")
print(f"MAE      : ${rf_mae:,.2f}")
print(f"RMSE     : ${rf_rmse:,.2f}")

# ── STEP 7: Model Comparison Chart ────────────────
models = ['Linear Regression', 'Random Forest']
r2_scores = [lr_r2, rf_r2]
colors = ['#2E75B6', '#1B3A6B']

plt.figure(figsize=(7, 5))
bars = plt.bar(models, r2_scores, color=colors, width=0.4)
for bar, score in zip(bars, r2_scores):
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.005,
             f'{score:.4f}', ha='center',
             fontsize=12, fontweight='bold')
plt.ylim(0, 1.1)
plt.title('Model R² Score Comparison',
          fontsize=15, fontweight='bold')
plt.ylabel('R² Score')
plt.tight_layout()
plt.savefig('chart3_model_comparison.png', dpi=150)
plt.show()
print("Chart 3 saved!")

# ── STEP 8: Actual vs Predicted Chart ─────────────
plt.figure(figsize=(9, 5))
plt.scatter(y_test, rf_pred, alpha=0.5,
            color='#2E75B6', label='RF Predicted')
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         'r--', lw=2, label='Perfect Fit')
plt.xlabel('Actual Price ($)')
plt.ylabel('Predicted Price ($)')
plt.title('Random Forest — Actual vs Predicted',
          fontsize=13, fontweight='bold')
plt.legend()
plt.tight_layout()
plt.savefig('chart4_actual_vs_predicted.png', dpi=150)
plt.show()
print("Chart 4 saved!")

# ── STEP 9: Feature Importance ────────────────────
feat_imp = pd.Series(rf.feature_importances_,
                     index=X.columns)\
             .sort_values(ascending=False).head(10)

plt.figure(figsize=(9, 5))
feat_imp.plot(kind='bar', color='#2E75B6')
plt.title('Top 10 Important Features',
          fontsize=13, fontweight='bold')
plt.ylabel('Importance Score')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('chart5_feature_importance.png', dpi=150)
plt.show()
print("Chart 5 saved!")

# ── STEP 10: Final Summary ────────────────────────
winner = "Random Forest 🏆" if rf_r2 > lr_r2 else "Linear Regression 🏆"
print(f"""
╔══════════════════════════════════════════════════════╗
║            FINAL MODEL COMPARISON                    ║
╠══════════════════════════════════════════════════════╣
║  Model               R²       MAE          RMSE      ║
║  Linear Regression  {lr_r2:.3f}   ${lr_mae:>10,.0f}  ${lr_rmse:>10,.0f} ║
║  Random Forest      {rf_r2:.3f}   ${rf_mae:>10,.0f}  ${rf_rmse:>10,.0f} ║
╠══════════════════════════════════════════════════════╣
║  Winner: {winner:<43}║
╚══════════════════════════════════════════════════════╝
""")
print("✅ House Price Prediction Complete!")
print("📊 5 charts saved in your project folder!")