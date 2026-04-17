import streamlit as st
import pandas as pd
import joblib
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


load_dotenv()


st.set_page_config(page_title="Churn Agent", layout="wide")


data = joblib.load("full_pipeline.pkl")

model = data["model"]
scaler = data["scaler"]
threshold = data["threshold"]
features = data["features"]

num_cols = ['Age', 'Tenure', 'Usage Frequency', 
            'Support Calls', 'Payment Delay', 
            'Total Spend', 'Last Interaction']


llm = ChatGroq(model="llama-3.1-8b-instant")

documents = [
    "Customers with high support calls are likely to churn",
    "Low tenure increases churn risk",
    "High payment delays indicate dissatisfaction",
    "Low usage frequency signals disengagement",
    "Loyal customers with high tenure and usage have low churn risk"
]

embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_db = Chroma.from_texts(documents, embedding)

def get_insights(query):
    results = vector_db.similarity_search(query, k=3)
    return " ".join(list(set([r.page_content for r in results])))


def create_query(input_df):
    query_parts = []

    if input_df["Support Calls"].values[0] > 3:
        query_parts.append("high support calls churn")

    if input_df["Tenure"].values[0] < 3:
        query_parts.append("low tenure churn")

    if input_df["Usage Frequency"].values[0] < 3:
        query_parts.append("low usage churn")

    if input_df["Payment Delay"].values[0] > 5:
        query_parts.append("payment delay churn")

    if not query_parts:
        query_parts.append("loyal customer behavior")

    return " ".join(query_parts)


def predict_churn(input_df):
    input_df = pd.get_dummies(input_df)
    input_df = input_df.reindex(columns=features, fill_value=0)
    input_df[num_cols] = scaler.transform(input_df[num_cols])

    prob = model.predict_proba(input_df)[0][1]
    prob = round(prob, 4)
    prob = min(prob, 0.99)

    pred = int(prob > threshold)

    return pred, prob

def generate_advice(pred, prob, insights):

    if prob > 0.7:
        risk = "High"
    elif prob > 0.4:
        risk = "Medium"
    else:
        risk = "Low"

    prompt = f"""
    Prediction: {"Churn" if pred==1 else "No Churn"}
    Probability: {prob}
    Risk Level: {risk}

    Insights: {insights}

    IMPORTANT:
    - Do NOT change the risk level
    - If probability is low → risk MUST be Low
    - If prediction is No Churn → explain LOW risk

    Provide:
    - Reason
    - Risk Level (must be {risk})
    - Retention strategy ONLY if risk is Medium or High
    """

    response = llm.invoke(prompt)
    return response.content


st.title("Customer Churn Prediction Agent")

col1, col2 = st.columns([1,2])

with col1:
    st.subheader("Customer Details")

    age = st.number_input("Age", 18, 100)
    tenure = st.number_input("Tenure", 0, 20)
    usage = st.number_input("Usage Frequency", 0, 10)
    support = st.number_input("Support Calls", 0, 20)
    delay = st.number_input("Payment Delay", 0, 30)
    spend = st.number_input("Total Spend", 0, 10000)
    last = st.number_input("Last Interaction", 0, 30)

    gender = st.selectbox("Gender", ["Male", "Female"])
    sub = st.selectbox("Subscription Type", ["Basic", "Standard", "Premium"])
    contract = st.selectbox("Contract Length", ["Monthly", "Quarterly", "Yearly"])

    predict_btn = st.button("Predict Churn")

with col2:
    st.subheader("Prediction Result")

    if predict_btn:
        input_data = pd.DataFrame([{
            "Age": age,
            "Tenure": tenure,
            "Usage Frequency": usage,
            "Support Calls": support,
            "Payment Delay": delay,
            "Total Spend": spend,
            "Last Interaction": last,
            "Gender": gender,
            "Subscription Type": sub,
            "Contract Length": contract
        }])

        pred, prob = predict_churn(input_data)


        query = create_query(input_data)
        insights = get_insights(query)

        advice = generate_advice(pred, prob, insights)

        st.success("Churn" if pred == 1 else "No Churn")
        st.write(f"Confidence: {prob*100:.2f}%")

        st.subheader("Insights")
        st.write(insights)

        st.subheader(" AI Recommendations")
        st.write(advice)

    else:
        st.info("Enter details and click Predict ")