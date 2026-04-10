import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# --- Page Configurations ---
st.set_page_config(page_title="Customer Churn Predictor", layout="wide", page_icon="📈")

# --- Custom Styling (Premium Feel) ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"]  {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Header typography */
    h1 {
        font-weight: 800;
        background: -webkit-linear-gradient(45deg, #FF6B6B, #C06C84, #6C5B7B, #355C7D);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: gradient-animation 6s infinite ease-in-out;
    }
    h2, h3 {
        color: #355C7D;
    }
    
    @keyframes gradient-animation {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Custom button styles */
    .stButton>button {
        background: linear-gradient(90deg, #FF416C 0%, #FF4B2B 100%);
        color: white;
        border: none;
        border-radius: 30px;
        font-size: 18px;
        font-weight: 600;
        padding: 0.6em 2em;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(255, 75, 43, 0.4);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(255, 75, 43, 0.6);
        color: white !important;
        border: none;
    }
    
    /* Insights section highlights */
    .highlight-positive {
        color: #4CAF50;
        font-weight: bold;
    }
    .highlight-negative {
        color: #F44336;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# --- Helper Functions ---
@st.cache_resource
def load_models():
    model_dir = "model"
    encoder = joblib.load(os.path.join(model_dir, 'encoder.pkl'))
    scaler = joblib.load(os.path.join(model_dir, 'scaler.pkl'))
    model = joblib.load(os.path.join(model_dir, 'best_model.pkl'))
    features = joblib.load(os.path.join(model_dir, 'features.pkl'))
    return encoder, scaler, model, features

def group_tenure_val(tenure):
    if tenure <= 12:
        return '0-12'
    elif tenure <= 24:
        return '13-24'
    elif tenure <= 48:
        return '25-48'
    else:
        return '49+'

# --- Main App ---
st.title("📈 IntelliRetention: Customer Churn Predictor")
st.markdown("Leverage advanced machine learning to proactively identify churn risks and define intelligent retention strategies.")

try:
    encoder, scaler, model, expected_features = load_models()
except FileNotFoundError:
    st.error("⚠️ Models not found. Please run the training pipeline first.")
    st.stop()

# Creating Tabs
tab1, tab2 = st.tabs(["🎯 Churn Predictor", "💡 Business Insights & Strategies"])

with tab1:
    st.markdown("### Customer Information Input")
    
    with st.container(border=True):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("#### Service Info")
            tenure = st.number_input("Tenure (Months)", min_value=0, max_value=120, value=12)
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            
        with col2:
            st.markdown("#### Features")
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
            
        with col3:
            st.markdown("#### Billing")
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=10.0, max_value=250.0, value=70.0)

    st.markdown("<br>", unsafe_allow_html=True)
    
    # Center predict button
    col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
    with col_btn2:
        predict_btn = st.button("🔮 Analyze Retention Risk", use_container_width=True)

    if predict_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Inference Logic
        raw_data = {
            'gender': ['Male'],
            'SeniorCitizen': [0],
            'Partner': ['No'],
            'Dependents': ['No'],
            'PhoneService': ['Yes'],
            'MultipleLines': ['No'],
            'InternetService': ['Fiber optic'],
            'OnlineSecurity': ['No'],
            'OnlineBackup': ['No'],
            'DeviceProtection': ['No'],
            'TechSupport': [tech_support],
            'StreamingTV': ['No'],
            'StreamingMovies': ['No'],
            'Contract': [contract],
            'PaperlessBilling': ['Yes'],
            'PaymentMethod': [payment_method],
            'tenure_group': [group_tenure_val(tenure)],
            'MonthlyCharges': [monthly_charges]
        }
        
        input_df = pd.DataFrame(raw_data)
        
        categorical_cols = encoder.feature_names_in_
        numerical_cols = scaler.feature_names_in_
        
        import warnings
        warnings.filterwarnings('ignore', category=UserWarning)
        
        num_scaled = scaler.transform(input_df[numerical_cols])
        num_scaled_df = pd.DataFrame(num_scaled, columns=numerical_cols)
        
        cat_encoded = encoder.transform(input_df[categorical_cols])
        cat_encoded_df = pd.DataFrame(cat_encoded, columns=encoder.get_feature_names_out(categorical_cols))
        
        final_input = pd.concat([num_scaled_df, cat_encoded_df], axis=1)
        
        for col in expected_features:
            if col not in final_input.columns:
                final_input[col] = 0
                
        final_input = final_input[expected_features]
        
        prob = model.predict_proba(final_input)[0][1]
        pred = model.predict(final_input)[0]
        
        with st.container(border=True):
            st.markdown("### 📊 Prediction Results")
            
            c1, c2 = st.columns([1, 2])
            with c1:
                if pred == 1:
                    st.error(f"## 🚨 CHURN RISK\n### Probability: {prob:.1%}")
                else:
                    st.success(f"## ✅ SAFE\n### Probability: {prob:.1%}")
                    
            with c2:
                st.markdown("#### Intelligent Diagnostics:")
                if pred == 1:
                    st.markdown(f"- 🔴 **Contract Type:** Relying on **{contract}** exposes us to immediate cancellation risk.")
                    st.markdown(f"- 🔴 **Tenure:** Only **{tenure} months** in the ecosystem—still in the high-risk phase.")
                    if tech_support == "No":
                        st.markdown("- 🔴 **Lack of Support:** Customer has NO structural technical support backing them up.")
                    st.markdown("> **Recommendation:** Trigger a customized promotional email extending a 20% discount if they upgrade to a One-Year plan today.")
                else:
                    st.markdown("- 🟢 **Stable Profile:** Customer profile signifies high retention probability.")
                    if contract != "Month-to-month":
                        st.markdown(f"- 🟢 **Contract:** Secured in a stable **{contract}** commitment.")
                    if tenure > 24:
                        st.markdown(f"- 🟢 **Loyalty:** Demonstrated strong loyalty over **{tenure} months**.")
                    st.markdown("> **Recommendation:** Customer is prime for upsell opportunities. Suggest higher tier bandwidth or add-on entertainment services.")

with tab2:
    st.markdown("### Strategic Retention Insights")
    st.markdown("Data-driven recommendations to stabilize the customer base and combat systemic churn trends derived from the underlying Machine Learning model.")
    
    col_insight1, col_insight2 = st.columns([1.5, 1])
    
    with col_insight1:
        with st.container(border=True):
            st.markdown("#### 🔍 Core Churn Drivers")
            st.markdown("""
            The predictive engine has isolated the most critical factors influencing customer departures:
            
            1. **New Customer Vulnerability:** Customers with short tenure (< 12 months) and Month-to-Month contracts have an abnormally high exit velocity.
            2. **Premium Utility Fatigue:** High monthly charges coupled with Fiber Optic service see a spike in churn unless mitigated by superior technical support.
            3. **Isolation Risks:** A lack of bundled services (like Tech Support, Online Security) leaves customers without 'sticky' value multipliers.
            """)
            
            st.markdown("#### 🛡️ Actionable Retention Framework")
            st.markdown("""
            - **Proactive Upgrades:** Automatically offer incentivized discounts (e.g. first 3 months at 50%) for Month-to-Month customers willing to sign an annual contract.
            - **First-Year Nursing:** Implement an aggressive 90-day onboarding and check-in procedure to build brand habituation.
            - **Service Bundling:** Provide Tech Support and Security as free trials for at-risk Fiber Optic users to prove platform necessity and increase stickiness.
            """)
            
    with col_insight2:
        img_path = "images/feature_importance.png"
        if os.path.exists(img_path):
            st.image(img_path, caption="Top Model Feature Importances predicting Churn", use_container_width=True)
        else:
            st.info("Feature importance visualization is compiling...")
