import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(page_title="RetailIQ Analytics", layout="wide")

st.title("🏦 RetailIQ: Churn & Product Recommendation")
st.markdown("Predict customer churn risk and discover the Next Best Product to offer them.")

# Global list of countries for the expansion
GLOBAL_COUNTRIES = ['India', 'USA', 'UK', 'Australia', 'Germany', 'France', 'Singapore', 'UAE']

# --- 1. DATA LOADING & PREPROCESSING (WITH GLOBAL EXPANSION) ---
@st.cache_data
def load_and_prep_data():
    url = "https://raw.githubusercontent.com/sharmaroshan/Churn-Modelling-Dataset/master/Churn_Modelling.csv"
    
    try:
        df = pd.read_csv(url)
    except Exception:
        st.warning("⚠️ Internet data source unavailable. Running on auto-generated synthetic data.")
        np.random.seed(42)
        data = {
            'RowNumber': range(1, 1001),
            'CustomerId': np.random.randint(15600000, 15800000, 1000),
            'Surname': ['Simulated'] * 1000,
            'CreditScore': np.random.randint(300, 850, 1000),
            'Geography': np.random.choice(GLOBAL_COUNTRIES, 1000),
            'Gender': np.random.choice(['Male', 'Female'], 1000),
            'Age': np.random.randint(18, 80, 1000),
            'Tenure': np.random.randint(0, 11, 1000),
            'Balance': np.random.uniform(0, 250000, 1000),
            'NumOfProducts': np.random.randint(1, 5, 1000),
            'HasCrCard': np.random.choice([0, 1], 1000),
            'IsActiveMember': np.random.choice([0, 1], 1000),
            'EstimatedSalary': np.random.uniform(20000, 200000, 1000),
            'Exited': np.random.choice([0, 1], 1000, p=[0.8, 0.2]) 
        }
        df = pd.DataFrame(data)

    # Inject the new global countries into the dataset so the ML model can learn them
    np.random.seed(42) # Keeps the random assignment consistent across reloads
    df['Geography'] = np.random.choice(GLOBAL_COUNTRIES, size=len(df))

    # Drop columns that don't impact the ML model
    df = df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1, errors='ignore')
    
    # Encode categorical variables
    le_geo = LabelEncoder()
    le_gender = LabelEncoder()
    
    df['Geography'] = le_geo.fit_transform(df['Geography'])
    df['Gender'] = le_gender.fit_transform(df['Gender'])

    X = df.drop('Exited', axis=1)
    y = df['Exited']

    return df, X, y, le_geo, le_gender

df, X, y, le_geo, le_gender = load_and_prep_data()

# --- 2. MODEL TRAINING ---
@st.cache_resource
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

model = train_model(X, y)

# --- 3. RECOMMENDATION ENGINE LOGIC ---
def get_product_recommendation(age, balance, salary, num_products, has_card):
    recommendations = []
    
    if balance >= 100000:
        recommendations.append("🏆 Wealth Management & Portfolio Advisory")
    elif balance < 15000 and salary > 60000:
        recommendations.append("📈 High-Yield Savings Account / SIP")
        
    if has_card == 0 and salary >= 50000:
        recommendations.append("💳 Premium Rewards Credit Card")
        
    if age < 35 and salary > 70000:
        recommendations.append("🚗 Pre-approved Auto Loan")
    elif age >= 55:
        recommendations.append("🛡️ Retirement & Pension Planning")
        
    if num_products == 1 and balance > 20000:
        recommendations.append("💰 Fixed Deposit (FD) / Certificate of Deposit")
        
    if not recommendations:
        recommendations.append("📱 Digital Banking Premium Upgrade")
        
    return recommendations[:2]

# --- 4. DASHBOARD UI (SIDEBAR INPUTS) ---
st.sidebar.header("Customer Profile Input")
st.sidebar.markdown("Adjust the metrics to simulate a profile:")

# Updated Country Selectbox with sorted global countries
geography = st.sidebar.selectbox("Country", sorted(GLOBAL_COUNTRIES))
gender = st.sidebar.selectbox("Gender", ['Male', 'Female'])
age = st.sidebar.slider("Age", 18, 92, 35)
credit_score = st.sidebar.slider("Credit Score", 300, 850, 650)
tenure = st.sidebar.slider("Tenure (Years)", 0, 10, 5)
balance = st.sidebar.number_input("Account Balance ($)", min_value=0.0, max_value=250000.0, value=50000.0)
num_products = st.sidebar.slider("Number of Bank Products", 1, 4, 2)
has_cr_card = st.sidebar.selectbox("Has Credit Card?", [1, 0], format_func=lambda x: "Yes" if x==1 else "No")
is_active = st.sidebar.selectbox("Is Active Member?", [1, 0], format_func=lambda x: "Yes" if x==1 else "No")
estimated_salary = st.sidebar.number_input("Estimated Salary ($)", min_value=0.0, max_value=200000.0, value=60000.0)

# --- 5. PREDICTION & RECOMMENDATION LOGIC ---
input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Geography': [le_geo.transform([geography])[0]],
    'Gender': [le_gender.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active],
    'EstimatedSalary': [estimated_salary]
})

prediction = model.predict(input_data)[0]
prediction_proba = model.predict_proba(input_data)[0][1]

recommended_products = get_product_recommendation(age, balance, estimated_salary, num_products, has_cr_card)

# --- 6. DISPLAY RESULTS ---
st.header("Intelligence Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Churn Probability")
    st.progress(float(prediction_proba))
    st.write(f"**{prediction_proba * 100:.1f}%** chance of exiting.")

with col2:
    st.subheader("Risk Status")
    if prediction == 1:
        st.error("🚨 HIGH RISK")
    else:
        st.success("✅ LOW RISK")

with col3:
    st.subheader("Next Best Product")
    for prod in recommended_products:
        st.info(prod)

st.markdown("---")
st.subheader("Model Drivers")
feature_importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=True)
st.bar_chart(feature_importances)