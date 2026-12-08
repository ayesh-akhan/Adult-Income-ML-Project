"""Streamlit front-end. It never loads the model itself: everything goes through the FastAPI service."""
import os
import requests
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Adult Income Predictor", page_icon="💼", layout="wide")

def _explicit_api_url():
    """API address from env var API_URL or Streamlit secret API_URL; None when neither is set."""
    if os.getenv("API_URL"):
        return os.getenv("API_URL")
    try:
        return st.secrets["API_URL"]
    except Exception:
        return None


@st.cache_resource(show_spinner="Starting the prediction API...")
def ensure_local_api(url="http://127.0.0.1:8000"):
    """If no external API is configured, make sure a FastAPI server is answering on localhost:8000.
    If one is already running (local development) it is reused; otherwise api/main.py is started in a background
    thread of this same process. The app still talks to it over HTTP (POST /predict), exactly like a remote API."""
    import sys, threading, time
    try:
        if requests.get(f"{url}/health", timeout=2).status_code == 200:
            return url
    except requests.RequestException:
        pass
    import uvicorn
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    from api.main import app as fastapi_app
    server = uvicorn.Server(uvicorn.Config(fastapi_app, host="127.0.0.1", port=8000, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(60):
        try:
            if requests.get(f"{url}/health", timeout=2).status_code == 200:
                break
        except requests.RequestException:
            time.sleep(0.5)
    return url


API_URL = _explicit_api_url() or ensure_local_api()
st.title("💼 Adult Income Predictor")
st.caption("Predicts whether a person's annual income exceeds $50,000 (Adult / Census Income data). Prediction runs on a FastAPI service.")


@st.cache_data(ttl=300, show_spinner="Contacting API...")
def get_info(url):
    r = requests.get(f"{url}/model-info", timeout=60); r.raise_for_status(); return r.json()


try:
    info = get_info(API_URL)
except Exception as e:
    st.error(f"Cannot reach the API at {API_URL}. Start it first (uvicorn api.main:app) or set API_URL. Details: {e}")
    st.stop()

ch = info["choices"]
with st.sidebar:
    st.header("Model performance (test set)")
    st.caption(f"Model: **{info['model_name']}**")
    tm = info["test_metrics"]
    st.metric("ROC-AUC", f"{tm['roc_auc']:.4f}"); st.metric("Accuracy", f"{tm['accuracy']:.4f}")
    c1, c2 = st.columns(2); c1.metric("Precision", f"{tm['precision']:.3f}"); c2.metric("Recall", f"{tm['recall']:.3f}")
    st.metric("F1-score", f"{tm['f1']:.3f}")
    st.caption("Measured on a 20% stratified test set never used for training or model selection.")

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("Enter person details")
    with st.form("person"):
        a, b = st.columns(2)
        age = a.number_input("Age", 17, 100, 39)
        hours = b.number_input("Hours per week", 1, 99, 40)
        edu_map = {v: int(k) for k, v in ch["education-num"].items()}
        edu_label = a.selectbox("Education", sorted(edu_map, key=edu_map.get), index=sorted(edu_map, key=edu_map.get).index("Bachelors"))
        sex = b.selectbox("Sex", ch["sex"])
        marital = a.selectbox("Marital status", ch["marital-status"], index=ch["marital-status"].index("Never-married"))
        relationship = b.selectbox("Relationship", ch["relationship"], index=ch["relationship"].index("Not-in-family"))
        workclass = a.selectbox("Work class", ch["workclass"], index=ch["workclass"].index("Private"))
        occupation = b.selectbox("Occupation", ch["occupation"], index=ch["occupation"].index("Prof-specialty"))
        race = a.selectbox("Race", ch["race"], index=ch["race"].index("White"))
        country = b.selectbox("Native country", ch["native-country"], index=ch["native-country"].index("United-States"))
        gain = a.number_input("Capital gain ($)", 0, 99999, 0)
        loss = b.number_input("Capital loss ($)", 0, 4356, 0)
        go = st.form_submit_button("Predict income", type="primary")

with right:
    st.subheader("Prediction")
    if go:
        payload = dict(age=age, workclass=workclass, education_num=edu_map[edu_label], marital_status=marital, occupation=occupation,
                       relationship=relationship, race=race, sex=sex, capital_gain=gain, capital_loss=loss,
                       hours_per_week=hours, native_country=country)
        try:
            r = requests.post(f"{API_URL}/predict", json=payload, timeout=60)
            if r.status_code == 200:
                out = r.json()
                (st.success if out["prediction"] == 1 else st.info)(f"### Predicted income: **{out['income_class']}**")
                st.write(out["message"]); st.progress(out["probability_over_50k"], text=f"P(income > $50K) = {out['probability_over_50k']:.1%}")
                with st.expander("Request / response JSON"):
                    st.json(payload); st.json(out)
            else:
                st.error(f"API returned {r.status_code}: {r.text}")
        except requests.RequestException as e:
            st.error(f"Request failed: {e}")
    else:
        st.write("Fill the form and press **Predict income**.")

    st.subheader("Top 5 most important features")
    top = pd.DataFrame(info["top5_features"]).rename(columns={"feature": "Feature", "importance": "Importance (ΔROC-AUC)", "std": "Std"})
    st.dataframe(top, hide_index=True, width="stretch")
    st.bar_chart(top.set_index("Feature")["Importance (ΔROC-AUC)"])
    st.caption(info["importance_method"])
