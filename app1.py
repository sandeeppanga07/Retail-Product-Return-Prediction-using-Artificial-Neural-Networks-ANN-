
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Retail Return Prediction | ANN",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------------
st.markdown("""
<style>

    .stApp {
        background: linear-gradient(
            135deg,
            #0b132b 0%,
            #111c3a 55%,
            #1c2541 100%
        );
        color: #f4f7fb;
    }

    /* Remove Sidebar */
    [data-testid="stSidebar"] {
        display: none;
    }

    [data-testid="collapsedControl"] {
        display: none;
    }

    /* Main Heading */
    .main-title {
        font-size: 2.35rem;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 0.15rem;
    }

    .sub-title {
        color: #b8c7e0;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }

    .section-card {
        background: rgba(28, 37, 65, 0.88);
        border: 1px solid #344568;
        padding: 1.1rem 1.25rem;
        border-radius: 14px;
        margin-bottom: 1rem;
    }

    /* Metrics */
    div[data-testid="stMetric"] {
        background: #172442;
        border: 1px solid #344568;
        padding: 16px;
        border-radius: 12px;
    }

    div[data-testid="stMetricLabel"] {
        color: #b8c7e0;
    }

    .result-text {
        font-size: 1.25rem;
        font-weight: 700;
    }

    /* Prediction Button */
    .stButton > button {
        background: #5bc0eb;
        color: #071426;
        border: 0;
        border-radius: 9px;
        font-weight: 750;
        padding: 0.65rem 1rem;
        width: 100%;
    }

    .stButton > button:hover {
        background: #83d4f5;
        color: #071426;
    }

    footer {
        visibility: hidden;
    }

</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# CLASSIFICATION THRESHOLD
# ---------------------------------------------------------
THRESHOLD = 0.5


# ---------------------------------------------------------
# PROJECT BANNER IMAGE
# ---------------------------------------------------------
image_path = r"C:\Users\sande\Downloads\AI-Powered Retail Return Prediction (1).png"
try:
    st.image(
        image_path,
        use_container_width=True
    )

except Exception as e:
    st.error("Unable to load project banner image.")
    st.exception(e)


# ---------------------------------------------------------
# LOAD TRAINED MODEL AND PREPROCESSOR
# ---------------------------------------------------------
@st.cache_resource
def load_artifacts():

    ann_model = load_model("Retail_Product_return.keras")

    preprocessor = joblib.load("preprocessings")

    return ann_model, preprocessor


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
st.markdown(
    '<div class="main-title">Retail Product Return Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Artificial Neural Network (ANN) | '
    'Customer & Product Return Risk Analysis'
    '</div>',
    unsafe_allow_html=True
)


# ---------------------------------------------------------
# LOAD MODEL AND PREPROCESSOR
# ---------------------------------------------------------
try:

    model, preprocessing = load_artifacts()

except Exception as e:

    st.error(
        "Unable to load the ANN model or preprocessing file. "
        "Make sure Retail_Product_return.keras and preprocessings "
        "are present in the same folder as app.py."
    )

    st.exception(e)
    st.stop()


# ---------------------------------------------------------
# INPUT FORM
# ---------------------------------------------------------
with st.form("return_prediction_form"):

    # CUSTOMER INFORMATION
    st.markdown("### 👤 Customer Information")

    c1, c2, c3 = st.columns(3)

    with c1:

        customer_age = st.number_input(
            "Customer Age",
            min_value=1,
            max_value=100,
            value=30,
            step=1
        )

    with c2:

        device_type = st.selectbox(
            "Device Type",
            ["mobile", "desktop", "tablet"]
        )

    with c3:

        past_purchase_count = st.number_input(
            "Past Purchase Count",
            min_value=0,
            value=5,
            step=1
        )


    st.markdown("---")


    # PRODUCT INFORMATION
    st.markdown("### 🛒 Product & Purchase Information")

    c1, c2, c3 = st.columns(3)

    with c1:

        product_category = st.selectbox(
            "Product Category",
            [
                "sports",
                "electronics",
                "toys",
                "clothing",
                "home",
                "beauty"
            ]
        )

        product_price = st.number_input(
            "Product Price",
            min_value=0.0,
            value=1500.0,
            step=100.0
        )

    with c2:

        discount_percent = st.number_input(
            "Discount Percent",
            min_value=0.0,
            value=10.0,
            step=1.0
        )

        product_rating = st.number_input(
            "Product Rating",
            min_value=0.0,
            max_value=5.0,
            value=4.0,
            step=0.1
        )

    with c3:

        payment_method = st.selectbox(
            "Payment Method",
            [
                "paypal",
                "credit_card",
                "apple_pay",
                "debit_card"
            ]
        )

        used_coupon = st.selectbox(
            "Used Coupon?",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )


    st.markdown("---")


    # SHIPPING INFORMATION
    st.markdown("### 🚚 Shipping & Customer Behaviour")

    c1, c2, c3 = st.columns(3)

    with c1:

        shipping_method = st.selectbox(
            "Shipping Method",
            [
                "express",
                "standard",
                "same_day"
            ]
        )

        delivery_delay_days = st.number_input(
            "Delivery Delay (Days)",
            value=0.0,
            step=1.0
        )

    with c2:

        past_return_rate = st.number_input(
            "Past Return Rate",
            value=0.10,
            step=0.01,
            format="%.4f",
            help="Enter the value using the same scale as the training dataset."
        )

        session_length_minutes = st.number_input(
            "Session Length (Minutes)",
            min_value=0.0,
            value=15.0,
            step=1.0
        )

    with c3:

        num_product_views = st.number_input(
            "Number of Product Views",
            min_value=0,
            value=5,
            step=1
        )


    # SUBMIT BUTTON
    submitted = st.form_submit_button(
        "🔍 Predict Product Return",
        use_container_width=True
    )


# ---------------------------------------------------------
# PREDICTION
# ---------------------------------------------------------
if submitted:

    input_data = pd.DataFrame([{

        "customer_age": customer_age,

        "product_price": product_price,

        "discount_percent": discount_percent,

        "product_rating": product_rating,

        "past_purchase_count": past_purchase_count,

        "past_return_rate": past_return_rate,

        "delivery_delay_days": delivery_delay_days,

        "session_length_minutes": session_length_minutes,

        "num_product_views": num_product_views,

        "device_type": device_type,

        "product_category": product_category,

        "shipping_method": shipping_method,

        "payment_method": payment_method,

        "used_coupon": used_coupon

    }])


    try:

        # APPLY PREPROCESSING
        processed_input = preprocessing.transform(input_data)


        # ANN MODEL PREDICTION
        probability = float(

            np.asarray(

                model.predict(
                    processed_input,
                    verbose=0
                )

            ).reshape(-1)[0]

        )

        probability = float(
            np.clip(probability, 0.0, 1.0)
        )


        # APPLY 0.5 THRESHOLD
        prediction = int(probability >= THRESHOLD)


        # -------------------------------------------------
        # DISPLAY RESULTS
        # -------------------------------------------------
        st.markdown("---")

        st.markdown("## 📊 Prediction Result")


        m1, m2 = st.columns(2)


        with m1:

            st.metric(
                "Return Probability",
                f"{probability * 100:.2f}%"
            )


        with m2:

            st.metric(
                "Non-return Probability",
                f"{(1 - probability) * 100:.2f}%"
            )


        # PROBABILITY BAR
        st.progress(probability)


        # -------------------------------------------------
        # RETURN PREDICTION
        # -------------------------------------------------
        if prediction == 1:

            st.error(
                "⚠️ Product is predicted to be RETURNED "
                "(Threshold: 50%)."
            )

            st.markdown(
                '<div class="result-text">'
                'High Return Prediction'
                '</div>',
                unsafe_allow_html=True
            )


        else:

            st.success(
                "✅ Product is predicted NOT TO BE RETURNED "
                "(Threshold: 50%)."
            )

            st.markdown(
                '<div class="result-text">'
                'Non-return Prediction'
                '</div>',
                unsafe_allow_html=True
            )


        # -------------------------------------------------
        # THRESHOLD INFORMATION
        # -------------------------------------------------
        st.caption(
            "The probability is the ANN model's estimated "
            "probability for class 1 (returned = 1). "
            "The classification threshold is 0.50 (50%)."
        )


        # -------------------------------------------------
        # INPUT DATA
        # -------------------------------------------------
        with st.expander("View Submitted Input Data"):

            st.dataframe(
                input_data,
                use_container_width=True
            )


    except Exception as e:

        st.error(
            "Prediction failed. Check that the saved "
            "preprocessing object was fitted on the same "
            "training features and that the ANN model "
            "was trained with that preprocessor."
        )

        st.exception(e)


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.markdown("---")

st.caption(
    "Retail Product Return Prediction | ANN Machine Learning Project"
)
