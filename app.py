import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="AI Credit Approval",
    page_icon="💳",
    layout="wide"
)

st.title("💳 AI Credit Card Approval System")
st.caption("Machine Learning Based Credit Risk Assessment")

@st.cache_resource
def train_model():
    np.random.seed(42)
    n = 3000

    df = pd.DataFrame({
        "income": np.random.randint(150000, 1500000, n),
        "age": np.random.randint(21, 65, n),
        "credit_history": np.random.randint(0, 20, n),
        "debt": np.random.randint(0, 500000, n),
        "defaults": np.random.randint(0, 3, n),
        "utilization": np.random.uniform(0, 100, n)
    })

    score = (
        (df.income > 400000).astype(int) * 2
        + (df.credit_history > 2).astype(int) * 2
        + (df.debt < 200000).astype(int)
        + (df.defaults == 0).astype(int) * 3
        + (df.utilization < 50).astype(int)
    )

    df["approved"] = (score >= 5).astype(int)

    X = df.drop(columns="approved")
    y = df["approved"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=150, random_state=42
    )
    model.fit(X_train, y_train)

    accuracy = accuracy_score(y_test, model.predict(X_test))
    return model, accuracy, X.columns, df

model, accuracy, columns, dataset = train_model()

menu = st.sidebar.selectbox(
    "Navigation",
    ["Home", "Credit Application", "Analytics", "Model Information"]
)

if menu == "Home":
    st.subheader("Dashboard")

    c1, c2, c3 = st.columns(3)
    c1.metric("Training records", len(dataset))
    c2.metric("Model accuracy", f"{accuracy*100:.2f}%")
    c3.metric("Features", len(columns))

    st.info("This is an educational ML demonstration using synthetic data.")

    fig = px.histogram(
        dataset, x="income", color="approved",
        title="Income distribution by synthetic training label"
    )
    st.plotly_chart(fig, use_container_width=True)

elif menu == "Credit Application":
    st.subheader("Applicant Information")

    with st.form("credit_form"):
        name = st.text_input("Applicant name")
        age = st.number_input("Age", 21, 100, 25)
        income = st.number_input("Annual income (INR)", 0, 10000000, 500000)
        history = st.number_input("Credit history (years)", 0, 50, 3)
        debt = st.number_input("Existing debt (INR)", 0, 10000000, 100000)
        defaults = st.number_input("Previous defaults", 0, 20, 0)
        utilization = st.slider("Credit utilization (%)", 0, 100, 30)

        submitted = st.form_submit_button("Analyze Application")

    if submitted:
        if not name.strip():
            st.error("Please enter the applicant name.")
        else:
            data = pd.DataFrame([{
                "income": income,
                "age": age,
                "credit_history": history,
                "debt": debt,
                "defaults": defaults,
                "utilization": utilization
            }])

            prediction = model.predict(data)[0]
            probability = model.predict_proba(data)[0][1]

            st.subheader("Assessment Result")
            st.write("Applicant:", name)
            st.metric("Model estimated approval probability", f"{probability*100:.2f}%")

            if prediction == 1:
                st.success("Model classification: Approval eligible")
            else:
                st.warning("Model classification: Further review required")

            st.caption(
                "Educational demonstration only. Not a real lending decision."
            )

elif menu == "Analytics":
    st.subheader("Dataset Analytics")

    counts = dataset["approved"].value_counts().rename(
        index={0: "Further review", 1: "Approval eligible"}
    )
    st.plotly_chart(
        px.pie(
            values=counts.values,
            names=counts.index,
            title="Synthetic training label distribution"
        ),
        use_container_width=True
    )

    st.plotly_chart(
        px.bar(
            x=columns,
            y=model.feature_importances_,
            title="Random Forest feature importance"
        ),
        use_container_width=True
    )

elif menu == "Model Information":
    st.subheader("Machine Learning Information")
    st.write("Algorithm: Random Forest Classifier")
    st.write("Dataset: 3,000 synthetic records")
    st.write("Evaluation accuracy:", f"{accuracy*100:.2f}%")
    st.write("Input features:", list(columns))
    st.write("Training and test split: 80% / 20%")
    st.warning("Synthetic labels and accuracy do not establish real-world creditworthiness.")

