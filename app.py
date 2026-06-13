# =====================================================
#   HOUSE PRICE PREDICTION — IMPROVED WEB APP
#   Features: Neighbourhood Filter, Price Category,
#             Model Comparison, Similar Houses Chart
#   By: Bhavyasri Innamuri
# =====================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LinearRegression

# Page config
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>
    .title-box {
        background: linear-gradient(135deg, #1B3A6B, #2E75B6);
        padding: 30px; border-radius: 15px;
        text-align: center; margin-bottom: 30px;
    }
    .title-box h1 { color: white; font-size: 2.2em; margin: 0; }
    .title-box p  { color: #c8ddf0; margin: 8px 0 0 0; }

    .result-box {
        background: linear-gradient(135deg, #1B3A6B, #2E75B6);
        padding: 25px; border-radius: 15px;
        text-align: center; margin-top: 25px;
    }
    .result-box h2 { color: white; margin: 0; font-size: 1.3em; }
    .result-box h1 { color: #FFD700; font-size: 2.5em; margin: 10px 0 0 0; }

    .category-affordable {
        background: #d4edda; border-left: 5px solid #28a745;
        padding: 15px; border-radius: 10px; margin: 15px 0;
    }
    .category-mid {
        background: #fff3cd; border-left: 5px solid #ffc107;
        padding: 15px; border-radius: 10px; margin: 15px 0;
    }
    .category-premium {
        background: #f8d7da; border-left: 5px solid #dc3545;
        padding: 15px; border-radius: 10px; margin: 15px 0;
    }

    .compare-box {
        background: white; padding: 15px;
        border-radius: 10px; border: 2px solid #2E75B6;
        text-align: center; margin: 10px 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }

    .stButton > button {
        background: linear-gradient(135deg, #1B3A6B, #2E75B6);
        color: white; border: none;
        padding: 12px 40px; font-size: 1.1em;
        border-radius: 25px; width: 100%;
        font-weight: bold;
    }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Load Model & Dataset ───────────────────────────
@st.cache_resource
def load_model():
    model   = joblib.load('model/house_model.pkl')
    columns = joblib.load('model/feature_columns.pkl')
    return model, columns

@st.cache_data
def load_data():
    df = pd.read_csv('dataset/train.csv')
    return df

model, feature_columns = load_model()
df_raw = load_data()

# Train Linear Regression for comparison
@st.cache_resource
def load_lr_model():
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split
    df = load_data()

    # Drop columns safely
    drop_cols = ['Alley','PoolQC','Fence','MiscFeature','FireplaceQu']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Fill missing numeric
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # Encode categorical
    cat_cols = df.select_dtypes(include=['object']).columns
    le = LabelEncoder()
    for col in cat_cols:
        df[col] = pd.Series(le.fit_transform(df[col].astype(str)), index=df.index)

    # Check which target/id columns exist
    drop_targets = [c for c in ['SalePrice','Id','id'] if c in df.columns]
    target_col = 'Price' if 'Price' in df.columns else ('SalePrice' if 'SalePrice' in df.columns else df.columns[-1])

    X = df.drop(columns=drop_targets)
    y = df[target_col]

    # Use only feature_columns to match RF model
    X = X[[c for c in feature_columns if c in X.columns]]

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42)

    lr = LinearRegression()
    lr.fit(X_train, y_train)
    return lr
lr_model = load_lr_model()

# Postal code list from dataset
postal_codes = sorted(df_raw['Postal Code'].astype(int).unique().tolist())

# Average price per postal code from dataset
postal_avg = df_raw.groupby('Postal Code')['Price'].mean()

# ── HEADER ────────────────────────────────────────
st.markdown("""
<div class="title-box">
    <h1>🏠 House Price Predictor</h1>
    <p>AI-Powered Price Prediction using Machine Learning</p>
    <p style="color:#a0c4e8; font-size:0.85em;">
        Linear Regression vs Random Forest | By Bhavyasri Innamuri
    </p>
</div>
""", unsafe_allow_html=True)

# ── POSTAL CODE FILTER ──────────────────────────
st.markdown("### 📍 Select Postal Code")
selected_code = st.selectbox(
    "Choose a postal code:",
    options=postal_codes
)

avg_price = postal_avg.get(selected_code, df_raw['Price'].mean())
st.info(f"📊 Average house price in postal code **{selected_code}**: ₹{avg_price:,.0f}")

st.markdown("---")

# ── PROPERTY DETAILS INPUT ───────────────────────
st.markdown("### 🏡 Enter Property Details")
col1, col2, col3 = st.columns(3)

with col1:
    purchase_year = st.number_input("Year of Purchase", 2000, 2025, 2015)
    bedrooms = st.number_input("Bedrooms", 0, 20, 3)
    bathrooms = st.number_input("Bathrooms", 0.0, 10.0, 2.0, step=0.25)
    living_area = st.number_input("Living area", 0, 20000, 2920)
    lot_area = st.number_input("Lot area", 0, 200000, 4000)

with col2:
    floors = st.number_input("Number of floors", 0.0, 5.0, 1.5, step=0.5)
    waterfront = st.selectbox("Waterfront present", [0, 1], index=0)
    views = st.number_input("Number of views", 0, 10, 0)
    condition = st.slider("Condition of the house", 0, 5, 3)
    grade = st.slider("Grade of the house", 0, 10, 8)

with col3:
    area_house = st.number_input("Area excluding basement", 0, 20000, 1910)
    basement_area = st.number_input("Area of the basement", 0, 10000, 1010)
    built_year = st.number_input("Built Year", 1800, 2030, 1909)
    renovation_year = st.number_input("Renovation Year", 0, 2030, 0)
    postal_code = st.number_input("Postal Code", 0, 999999, selected_code)

# ── PREDICT BUTTON ────────────────────────────────
if st.button("🔍 Predict House Price"):

    # Build input dataframe
    input_data = pd.DataFrame(
        np.zeros((1, len(feature_columns))),
        columns=feature_columns
    )
    known = {
        'Date': purchase_year,
        'number of bedrooms': bedrooms,
        'number of bathrooms': bathrooms,
        'living area': living_area,
        'lot area': lot_area,
        'number of floors': floors,
        'waterfront present': waterfront,
        'number of views': views,
        'condition of the house': condition,
        'grade of the house': grade,
        'Area of the house(excluding basement)': area_house,
        'Area of the basement': basement_area,
        'Built Year': built_year,
        'Renovation Year': renovation_year,
        'Postal Code': postal_code,
    }
    for col, val in known.items():
        if col in input_data.columns:
            input_data[col] = val

    defaults = df_raw[df_raw['Postal Code'] == postal_code].median(numeric_only=True)
    for col in input_data.columns:
        if input_data[col].iloc[0] == 0 and col in defaults.index:
            input_data[col] = defaults[col]

    # ── Predictions ───────────────────────────────
    rf_pred = model.predict(input_data)[0]
    lr_pred = lr_model.predict(input_data)[0]
    rf_pred = max(rf_pred, 0)
    lr_pred = max(lr_pred, 0)

    rf_inr = rf_pred
    lr_inr = lr_pred
    best = rf_inr

    low = best * 0.90
    high = best * 1.10

    # ── Main Result ───────────────────────────────
    st.markdown(f"""
    <div class="result-box">
        <h2>🏠 Estimated House Price</h2>
        <h1>₹{best:,.0f}</h1>
        <p style="color:#c8ddf0; font-size:0.9em;">
            Postal Code: {selected_code}
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.info(f"💡 Price range: **₹{low:,.0f}** — **₹{high:,.0f}**")

    # ── Price Category Label ───────────────────────
    st.markdown("### 🏷️ Price Category")
    if best < 5000000:
        st.markdown(f"""
        <div class="category-affordable">
            🟢 <b>AFFORDABLE</b> — Great value for money!<br>
            <small>Price below ₹50 Lakhs</small>
        </div>""", unsafe_allow_html=True)
    elif best < 10000000:
        st.markdown(f"""
        <div class="category-mid">
            🟡 <b>MID RANGE</b> — Good investment choice!<br>
            <small>Price between ₹50 Lakhs – ₹1 Crore</small>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="category-premium">
            🔴 <b>PREMIUM</b> — Luxury property!<br>
            <small>Price above ₹1 Crore</small>
        </div>""", unsafe_allow_html=True)

    # ── Model Comparison ──────────────────────────
    st.markdown("### 🤖 Model Comparison")
    col3, col4 = st.columns(2)

    with col3:
        st.markdown(f"""
        <div class="compare-box">
            <h4 style="color:#1B3A6B; margin:0;">🌲 Random Forest</h4>
            <h2 style="color:#2E75B6; margin:8px 0;">₹{rf_inr:,.0f}</h2>
            <p style="color:#888; margin:0; font-size:0.85em;">
                Best Model ⭐<br>USD ${rf_pred:,.0f}
            </p>
        </div>""", unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="compare-box">
            <h4 style="color:#1B3A6B; margin:0;">📈 Linear Regression</h4>
            <h2 style="color:#2E75B6; margin:8px 0;">₹{lr_inr:,.0f}</h2>
            <p style="color:#888; margin:0; font-size:0.85em;">
                Baseline Model<br>USD ${lr_pred:,.0f}
            </p>
        </div>""", unsafe_allow_html=True)

    # Model comparison bar chart
    fig, ax = plt.subplots(figsize=(6, 3))
    models_list = ['Linear Regression', 'Random Forest']
    prices      = [lr_inr, rf_inr]
    colors      = ['#2E75B6', '#1B3A6B']
    bars = ax.bar(models_list, prices, color=colors, width=0.4)
    for bar, price in zip(bars, prices):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + max(prices)*0.01,
                f'₹{price:,.0f}',
                ha='center', fontsize=9, fontweight='bold')
    ax.set_title('Model Prediction Comparison', fontweight='bold')
    ax.set_ylabel('Predicted Price (₹)')
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda x, _: f'₹{x:,.0f}'))
    plt.tight_layout()
    st.pyplot(fig)

    # ── Similar Properties Chart ───────────────────
    st.markdown("### 🏘️ Similar Properties in This Postal Code")

    neigh_df = df_raw[df_raw['Postal Code'] == selected_code].copy()

    if len(neigh_df) > 0:
        neigh_df = neigh_df.sort_values('Price')
        neigh_df['Price_INR'] = neigh_df['Price']

        fig2, ax2 = plt.subplots(figsize=(8, 4))
        ax2.scatter(neigh_df['living area'],
                    neigh_df['Price_INR'],
                    alpha=0.6, color='#2E75B6',
                    label='Similar Properties', s=60)
        ax2.axhline(y=best, color='red', linestyle='--', lw=2,
                    label=f'Your Property: ₹{best:,.0f}')
        ax2.set_xlabel('Living area')
        ax2.set_ylabel('Price (₹)')
        ax2.set_title(
            f'Properties in postal code {selected_code}',
            fontweight='bold')
        ax2.yaxis.set_major_formatter(
            FuncFormatter(lambda x, _: f'₹{x/100000:.0f}L'))
        ax2.legend()
        plt.tight_layout()
        st.pyplot(fig2)

        # Show stats
        col5, col6, col7 = st.columns(3)
        with col5:
            st.metric("🏠 Properties in area",
                      f"{len(neigh_df)}")
        with col6:
            st.metric("📉 Lowest Price",
                      f"₹{neigh_df['Price_INR'].min():,.0f}")
        with col7:
            st.metric("📈 Highest Price",
                      f"₹{neigh_df['Price_INR'].max():,.0f}")
    else:
        st.warning("No similar properties found for this postal code.")

    # ── Key Factors ───────────────────────────────
    st.markdown("### 📊 Key Factors Used")
    factors_df = pd.DataFrame({
        'Factor': ['Bedrooms', 'Living area',
                   'Built Year', 'Postal Code', 'Bathrooms'],
        'Value': [f"{bedrooms}", f"{living_area:,} sq ft",
                  str(built_year), str(postal_code), str(bathrooms)]
    })
    st.table(factors_df)

# ── Footer ─────────────────────────────────────────
st.markdown("---")
st.markdown("""
<p style="text-align:center; color:#888; font-size:0.85em;">
    Built with Python • Scikit-learn • Streamlit • Matplotlib<br>
    House Price Prediction | By Bhavyasri Innamuri
</p>
""", unsafe_allow_html=True)