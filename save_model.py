# =====================================================
#   SAVE MODEL — House Price Prediction
#   By: Bhavyasri Innamuri
# =====================================================

import pandas as pd
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# Load dataset
print("Loading dataset...")
df = pd.read_csv('dataset/train.csv')

print("Dataset Shape:", df.shape)
# Preprocessing
df.drop(columns=['Alley', 'PoolQC', 'Fence',
                 'MiscFeature', 'FireplaceQu'], inplace=True, errors='ignore')

num_cols = df.select_dtypes(include=[np.number]).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

cat_cols = df.select_dtypes(include=['object']).columns
le_dict = {}
for col in cat_cols:
    le = LabelEncoder()
    encoded = le.fit_transform(df[col].astype(str))
    df[col] = pd.Series(encoded, index=df.index)
    le_dict[col] = le

X = df.drop(columns=['Price', 'id'], errors='ignore')
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Train model
print("Training Random Forest...")
rf = RandomForestRegressor(n_estimators=100,
                            random_state=42,
                            n_jobs=-1)
rf.fit(X_train, y_train)
print("Training complete!")

# Save model
os.makedirs('model', exist_ok=True)
joblib.dump(rf, 'model/house_model.pkl')
joblib.dump(X.columns.tolist(), 'model/feature_columns.pkl')
joblib.dump(le_dict, 'model/label_encoders.pkl')

# Verify
print("\nVerifying saved files...")
for fname in ['house_model.pkl', 'feature_columns.pkl', 'label_encoders.pkl']:
    size = os.path.getsize(f'model/{fname}')
    print(f"  {fname}: {size:,} bytes {'✅' if size > 0 else '❌'}")

print("\n✅ Model saved! Now run: streamlit run app.py")