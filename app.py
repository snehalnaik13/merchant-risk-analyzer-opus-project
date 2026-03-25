import streamlit as st
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt

# ------------------ CONFIG ------------------
st.set_page_config(page_title="Merchant Risk Analyzer", layout="wide")

# ------------------ CACHE ------------------
@st.cache_data
def load_data():
    return pd.read_csv("models/processed_data.csv")

@st.cache_resource
def load_models():
    scaler = pickle.load(open("models/scaler.pkl", "rb"))
    iso = pickle.load(open("models/isolation_forest.pkl", "rb"))
    kmeans = pickle.load(open("models/kmeans.pkl", "rb"))
    tfidf = pickle.load(open("models/tfidf.pkl", "rb"))
    feature_cols = pickle.load(open("models/feature_columns.pkl", "rb"))
    return scaler, iso, kmeans, tfidf, feature_cols


data = load_data()
scaler, iso, kmeans, tfidf, feature_cols = load_models()

# ------------------ TITLE ------------------
st.title("AI Merchant Risk Analyzer")

# =========================================================
# 📊 DASHBOARD
# =========================================================

st.header("📊 Dashboard Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Merchants", len(data))
col2.metric("High Risk Merchants", (data["risk_score"] > 0.7).sum())
col3.metric("Anomalies Detected", (data["anomaly"] == -1).sum())

# ---------- CLUSTER DISTRIBUTION ----------
st.subheader("📦 Merchants per Cluster")

cluster_counts = data['cluster'].value_counts().sort_index()

fig1 = plt.figure()
cluster_counts.plot(kind='bar')
plt.xlabel("Cluster")
plt.ylabel("Merchants")
plt.title("Cluster Distribution")

st.pyplot(fig1)

# ---------- AVG RISK ----------
st.subheader("📊 Average Risk per Cluster")

avg_risk = data.groupby('cluster')['risk_score'].mean()

fig2 = plt.figure()
avg_risk.plot(kind='bar')
plt.xlabel("Cluster")
plt.ylabel("Avg Risk Score")
plt.title("Risk by Cluster")

st.pyplot(fig2)

# =========================================================
# 🔍 SEARCH MERCHANT
# =========================================================

st.header("🔎 Search Merchant by ID")

merchant_id = st.text_input("Enter Merchant ID")

if merchant_id:
    result = data[data["MERCHANTID"].astype(str) == merchant_id]

    if not result.empty:
        st.success("Merchant Found")

        row = result.iloc[0]

        col1, col2 = st.columns(2)

        col1.metric("Risk Score", round(row["risk_score"], 3))
        col2.metric("Cluster", int(row["cluster"]))

        st.write("### Merchant Details")
        st.dataframe(result)

    else:
        st.error("Merchant ID not found")

# =========================================================
# 📈 TOP RISKY
# =========================================================

st.header("⚠️ Top Risky Merchants")

top_risky = data.sort_values(by="risk_score", ascending=False).head(10)
st.dataframe(top_risky[['MERCHANTID', 'risk_score', 'cluster']])

# =========================================================
# 🔍 ANALYZE NEW MERCHANT
# =========================================================

st.header("🧠 Analyze New Merchant")

col1, col2 = st.columns(2)

txn_count = col1.number_input("Transaction Count", min_value=1, value=10)
total_volume = col1.number_input("Total Volume", min_value=1.0, value=1000.0)
refund_amount = col2.number_input("Refund Amount", min_value=0.0, value=50.0)
chargeback_amount = col2.number_input("Chargeback Amount", min_value=0.0, value=20.0)

description = st.text_input("Description", "online gaming platform")

if st.button("Analyze Risk"):

    refund_rate = refund_amount / (total_volume + 1)
    chargeback_rate = chargeback_amount / (total_volume + 1)
    avg_txn_value = total_volume / txn_count
    txn_per_day = txn_count / 30

    base_features = {
        'txn_count': txn_count,
        'total_volume': total_volume,
        'refund_amount': refund_amount,
        'chargeback_amount': chargeback_amount,
        'refund_rate': refund_rate,
        'chargeback_rate': chargeback_rate,
        'avg_txn_value': avg_txn_value,
        'txn_per_day': txn_per_day
    }

    text_vec = tfidf.transform([description]).toarray()[0]

    input_dict = base_features.copy()
    for i in range(len(text_vec)):
        input_dict[str(i)] = text_vec[i]

    input_df = pd.DataFrame([input_dict])

    for col in feature_cols:
        if col not in input_df:
            input_df[col] = 0

    input_df = input_df[feature_cols]
    input_df.columns = input_df.columns.astype(str)

    X_scaled = scaler.transform(input_df)

    anomaly = iso.predict(X_scaled)[0]
    cluster = kmeans.predict(X_scaled)[0]

    risk_score = min(1.0, (
        0.3 * refund_rate +
        0.3 * chargeback_rate +
        0.2 * txn_per_day +
        0.2 * (1 if anomaly == -1 else 0)
    ))

    if risk_score < 0.3:
        label = "Low"
    elif risk_score < 0.7:
        label = "Medium"
    else:
        label = "High"

    st.success("Analysis Complete")

    col1, col2, col3 = st.columns(3)

    col1.metric("Risk Score", round(risk_score, 3))
    col2.metric("Risk Category", label)
    col3.metric("Cluster", int(cluster))

    st.write("### Explanation")

    reasons = []
    if refund_rate > 0.3:
        reasons.append("High refund rate")
    if chargeback_rate > 0.2:
        reasons.append("High chargeback rate")
    if anomaly == -1:
        reasons.append("Anomalous behavior")

    if not reasons:
        reasons.append("Normal behavior")

    for r in reasons:
        st.write("-", r)