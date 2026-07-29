import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(page_title="BankGuard Retention Engine", layout="wide")

st.title("🏦 BankGuard: Retention & Product Engine")
st.markdown("Predict customer churn risk and power targeted cross-selling.")

GLOBAL_COUNTRIES = ['India', 'USA', 'UK', 'Australia', 'Germany', 'France', 'Singapore', 'UAE']

# --- 1. DATA LOADING & PREPROCESSING ---
@st.cache_data
def load_and_prep_data():
    url = "https://raw.githubusercontent.com/sharmaroshan/Churn-Modelling-Dataset/master/Churn_Modelling.csv"
    try:
        df = pd.read_csv(url)
    except Exception:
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

    np.random.seed(42) 
    df['Geography'] = np.random.choice(GLOBAL_COUNTRIES, size=len(df))
    df = df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1, errors='ignore')
    
    le_geo = LabelEncoder()
    le_gender = LabelEncoder()
    
    df['Geography'] = le_geo.fit_transform(df['Geography'])
    df['Gender'] = le_gender.fit_transform(df['Gender'])

    X = df.drop('Exited', axis=1)
    y = df['Exited']

    return df, X, y, le_geo, le_gender

df, X, y, le_geo, le_gender = load_and_prep_data()

# --- 2. MODEL TRAINING (IMPROVED WEIGHTS & DEPTH) ---
@st.cache_resource
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Applied class_weight='balanced' and max_depth=12 to fix probability capping
    model = RandomForestClassifier(
        n_estimators=100, 
        random_state=42, 
        class_weight='balanced',
        max_depth=12
    )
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

# --- 4. NAVIGATION UI ---
st.sidebar.header("Navigation")
app_mode = st.sidebar.radio("Select Analysis Mode:", ["👤 Single Customer", "📁 Batch Data Upload"])

# --- 5. MODE 1: SINGLE CUSTOMER ---
if app_mode == "👤 Single Customer":
    st.sidebar.markdown("---")
    st.sidebar.header("Customer Profile Input")
    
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

# --- 6. MODE 2: BATCH DATA UPLOAD ---
elif app_mode == "📁 Batch Data Upload":
    st.header("Batch Churn Prediction")
    st.write("Upload a CSV file containing customer data to generate churn risk scores in bulk.")
    
    # Generate a template CSV for the user to download
    template_df = pd.DataFrame(columns=['CreditScore', 'Geography', 'Gender', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary'])
    csv_template = template_df.to_csv(index=False).encode('utf-8')
    
    st.download_button(
        label="📥 Download CSV Template",
        data=csv_template,
        file_name='bankguard_upload_template.csv',
        mime='text/csv',
    )
    
    st.markdown("---")
    uploaded_file = st.file_uploader("Upload your populated CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            # Read the uploaded CSV
            batch_df = pd.read_csv(uploaded_file)
            st.write("### Uploaded Data Preview")
            st.dataframe(batch_df.head())
            
            with st.spinner("Processing data and generating predictions..."):
                # Copy dataframe for processing
                process_df = batch_df.copy()
                
                # Encode categorical columns safely
                process_df['Geography'] = process_df['Geography'].apply(lambda x: x if x in le_geo.classes_ else le_geo.classes_[0])
                process_df['Gender'] = process_df['Gender'].apply(lambda x: x if x in le_gender.classes_ else le_gender.classes_[0])
                
                process_df['Geography'] = le_geo.transform(process_df['Geography'])
                process_df['Gender'] = le_gender.transform(process_df['Gender'])
                
                # Make Predictions
                predictions = model.predict(process_df[X.columns])
                probabilities = model.predict_proba(process_df[X.columns])[:, 1]
                
                # Append results to the original dataframe for display
                results_df = batch_df.copy()
                results_df['Churn Risk (%)'] = (probabilities * 100).round(2)
                results_df['Risk Status'] = ["🚨 High Risk" if p == 1 else "✅ Low Risk" for p in predictions]
                
                st.success("✅ Batch processing complete!")
                
                st.write("### Prediction Results")
                st.dataframe(results_df.style.applymap(lambda x: 'color: red' if x == '🚨 High Risk' else 'color: green', subset=['Risk Status']))
                
                # Provide download button for the results
                csv_results = results_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="💾 Download Predictions as CSV",
                    data=csv_results,
                    file_name='bankguard_batch_predictions.csv',
                    mime='text/csv',
                )
                
        except Exception as e:
            st.error(f"⚠️ Error processing file. Please ensure columns match the provided template exactly. Details: {e}")
