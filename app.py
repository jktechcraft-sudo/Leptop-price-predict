import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Laptop Price Predictor", page_icon="💻", layout="centered")

@st.cache_resource
def load_files():
    pipe = pickle.load(open("pipe.pkl", "rb"))
    df = pickle.load(open("df.pkl", "rb"))
    return pipe, df

pipe, df = load_files()

st.title("💻 Laptop Price Predictor")
st.caption("Fill in the specs and get an estimated price in ₹")

col1, col2 = st.columns(2)

with col1:
    company = st.selectbox("Brand", sorted(df["Company"].unique()))
    type_name = st.selectbox("Type", sorted(df["TypeName"].unique()))
    ram = st.selectbox("RAM (GB)", sorted(df["Ram"].unique()), index=3)
    weight = st.number_input("Weight (kg)", min_value=0.5, max_value=5.0, value=1.8, step=0.1)
    touchscreen = st.radio("Touchscreen", ["No", "Yes"], horizontal=True)
    ips = st.radio("IPS display", ["No", "Yes"], horizontal=True)

with col2:
    screen_size = st.number_input("Screen size (inches)", min_value=10.0, max_value=18.5, value=15.6, step=0.1)
    resolution = st.selectbox(
        "Screen resolution",
        ["1920x1080", "1366x768", "1600x900", "3840x2160", "3200x1800",
         "2880x1800", "2560x1600", "2560x1440", "2304x1440"],
    )
    cpu = st.selectbox("CPU", sorted(df["Cpu Brand"].unique()))
    ssd = st.selectbox("SSD (GB)", [0, 128, 256, 512, 1024], index=2)
    hdd = st.selectbox("HDD (GB)", [0, 128, 500, 1000, 2000])
    gpu = st.selectbox("GPU brand", sorted(df["Gpu Brand"].unique()))
    os_ = st.selectbox("Operating system", sorted(df["Os"].unique()))

if st.button("Predict Price", type="primary", use_container_width=True):
    x_res, y_res = map(int, resolution.split("x"))
    ppi = ((x_res ** 2 + y_res ** 2) ** 0.5) / screen_size

    query = pd.DataFrame([{
        "Company": company,
        "TypeName": type_name,
        "Ram": int(ram),
        "Weight": float(weight),
        "Touchscreen": 1 if touchscreen == "Yes" else 0,
        "Ips": 1 if ips == "Yes" else 0,
        "ppi": float(ppi),
        "Cpu Brand": cpu,
        "SSD": int(ssd),
        "HDD": int(hdd),
        "Gpu Brand": gpu,
        "Os": os_,
    }])

    # model was trained on log(price), so convert back with exp
    price = float(np.exp(pipe.predict(query)[0]))
    st.success(f"Estimated price: ₹ {price:,.0f}")
    st.caption(f"Likely range: ₹ {price*0.9:,.0f} – ₹ {price*1.1:,.0f}")
