import joblib
import streamlit as st
import pandas as pd
import sklearn
import matplotlib.pyplot as plt
import numpy as np

model = joblib.load("models/modeling_pipeline.joblib")

st.title("Прогнозування Відтоку Клієнтів для Телекомунікаційної компанії")
st.header("Інформація про клієнта")

tv = st.radio(
    "TV subscription:",
    options=[1, 0],
    format_func=lambda x: "Yes" if x == 1 else "No",
    index=None,
    horizontal=True,
)

movie = st.radio(
    "Movie package",
    options=[1, 0],
    format_func=lambda x: "Yes" if x == 1 else "No",
    index=None,
    horizontal=True,
)

sb_age = st.number_input(
    "Subscription age",
    min_value=0.0,
    value=None,
    step=0.01,
    placeholder="Enter subscription age",
)

bill = st.number_input(
    "Average bill",
    min_value=0.0,
    value=None,
    step=0.01,
    placeholder="Enter subscription age",
)

contract_missing = st.checkbox("Інформація про контракт відсутня ↓")

contract = st.number_input(
    "Remaining contract",
    min_value=0.0,
    value=None,
    step=0.01,
    placeholder="Enter subscription age",
    disabled=contract_missing,
)

failure = st.number_input(
    "Service failure count",
    min_value=0,
    value=None,
    step=1,
    placeholder="Enter subscription age",
)

traffic_missing = st.checkbox("Інформація про трафік відсутня ↓")

download = st.number_input(
    "Average download",
    min_value=0.0,
    value=None,
    step=0.1,
    placeholder="Enter subscription age",
    disabled=traffic_missing,
)

upload = st.number_input(
    "Average upload",
    min_value=0.0,
    value=None,
    step=0.1,
    placeholder="Enter subscription age",
    disabled=traffic_missing,
)

over_limit = st.number_input(
    "Download over limit",
    min_value=0,
    value=None,
    step=1,
    placeholder="Enter subscription age",
)

submit = st.button("Передбачити відток", type="primary")

if submit:
    st.header("Результати")
    if any(x is None for x in [tv, movie, sb_age, bill, failure, over_limit]):
        st.warning("Будь ласка, заповніть всі необхідні поля")
        st.stop()
    if not contract_missing and contract is None:
        st.warning("Будь ласка, введіть значення для Remaining contract")
        st.stop()
    if not traffic_missing and (download is None or upload is None):
        st.warning("Будь ласка, введіть інформацію про трафік")
        st.stop()
    if contract_missing:
        contract = np.nan
    if traffic_missing:
        download = np.nan
        upload = np.nan
    is_contract_missing = int(contract_missing)
    is_traffic_missing = int(traffic_missing)
    client_data = pd.DataFrame(
        {
            "is_tv_subscriber": [tv],
            "is_movie_package_subscriber": [movie],
            "subscription_age": [sb_age],
            "bill_avg": [bill],
            "reamining_contract": [contract],
            "service_failure_count": [failure],
            "download_avg": [download],
            "upload_avg": [upload],
            "download_over_limit": [over_limit],
            "is_contract_missing": [is_contract_missing],
            "is_traffic_missing": [is_traffic_missing],
        }
    )
    st.dataframe(client_data)
    probabilities = model.predict_proba(client_data)
    stay_probability = probabilities[0][0]
    churn_probability = probabilities[0][1]
    color = "red" if churn_probability >= 0.5 else "green"
    st.markdown(f"### :{color}[Ймовірність відтоку клієнта: {churn_probability:.2%}]")
    if churn_probability >= 0.5:
        st.error("Клієнт має високу ймовірність відтоку")
    else:
        st.success("Клієнт має низьку ймовірність відтоку")

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(
        ["Залишився", "Пішов"],
        [stay_probability * 100, churn_probability * 100],
        color=["mediumaquamarine", "salmon"],
    )
    ax.set_title("Порівняння рівнів відтоку та утримання клієнтів")
    ax.grid(axis="y", alpha=0.5)
    ax.bar_label(bars, fmt="%.2f%%", padding=1)
    st.pyplot(fig)
