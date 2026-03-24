# Author: Anushree R
# Email:  anushreerpoojary2611@gmail.com
# GitHub: github.com/AnushreeRPoojary

import streamlit as st
import requests
import numpy as np
from pathlib import Path
from PIL import Image
import plotly.graph_objects as go
import os

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="DocVerify AI",
    page_icon="🪪",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
  html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }
  .stApp { background: #0A0D14; color: #E8EAF0; }
  .hero {
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 50%, #0F172A 100%);
    border: 1px solid #1E3A5F; border-radius: 16px;
    padding: 40px 48px; margin-bottom: 32px;
    position: relative; overflow: hidden;
  }
  .hero::before {
    content: ''; position: absolute; top: -60px; right: -60px;
    width: 200px; height: 200px;
    background: radial-gradient(circle, rgba(59,130,246,0.15) 0%, transparent 70%);
    border-radius: 50%;
  }
  .hero-title {
    font-size: 2.4rem; font-weight: 700;
    background: linear-gradient(135deg, #60A5FA, #A78BFA);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin: 0 0 8px 0;
  }
  .hero-sub { color: #94A3B8; font-size: 1rem; }
  .badge {
    display: inline-block; background: rgba(59,130,246,0.1);
    border: 1px solid rgba(59,130,246,0.3); color: #60A5FA;
    padding: 4px 12px; border-radius: 20px; font-size: 0.75rem;
    font-weight: 500; margin-right: 8px; font-family: 'JetBrains Mono', monospace;
  }
  .api-badge {
    display: inline-block; background: rgba(16,185,129,0.1);
    border: 1px solid rgba(16,185,129,0.3); color: #34D399;
    padding: 4px 12px; border-radius: 20px; font-size: 0.75rem;
    font-weight: 500; margin-right: 8px; font-family: 'JetBrains Mono', monospace;
  }
  .result-card {
    background: linear-gradient(135deg, #0F172A, #1A2340);
    border: 1px solid #1E3A5F; border-radius: 12px; padding: 28px; margin-top: 16px;
  }
  .result-label {
    font-size: 2rem; font-weight: 700; color: #60A5FA;
    text-transform: uppercase; letter-spacing: 2px;
    font-family: 'JetBrains Mono', monospace;
  }
  .confidence-high { color: #34D399; }
  .confidence-med  { color: #FBBF24; }
  .confidence-low  { color: #F87171; }
  .metric-row { display: flex; gap: 16px; margin: 16px 0; }
  .metric-card {
    flex: 1; background: #0F172A; border: 1px solid #1E3A5F;
    border-radius: 10px; padding: 20px; text-align: center;
  }
  .metric-value {
    font-size: 1.8rem; font-weight: 700; color: #60A5FA;
    font-family: 'JetBrains Mono', monospace;
  }
  .metric-label {
    font-size: 0.75rem; color: #64748B;
    text-transform: uppercase; letter-spacing: 1px; margin-top: 4px;
  }
  .info-card {
    background: #0F172A; border: 1px solid #1E3A5F;
    border-radius: 10px; padding: 20px 24px; margin-top: 12px;
  }
  .stFileUploader > div {
    background: #0F172A !important; border: 2px dashed #1E3A5F !important;
    border-radius: 12px !important;
  }
  .stButton > button {
    background: linear-gradient(135deg, #2563EB, #7C3AED) !important;
    color: white !important; border: none !important; border-radius: 8px !important;
    font-family: 'Space Grotesk', sans-serif !important; font-weight: 600 !important;
    padding: 0.5rem 1.5rem !important; width: 100%;
  }
  div[data-testid="stImage"] img { border-radius: 10px; border: 1px solid #1E3A5F; }
  .stSpinner > div { border-top-color: #60A5FA !important; }
</style>
""", unsafe_allow_html=True)

DOC_INFO = {
    "aadhaar":         {"full_name": "Aadhaar Card",       "issuer": "UIDAI — Govt. of India",             "fields": "Name, DOB, Gender, Address, 12-digit UID",         "emoji": "🪪"},
    "pan_card":        {"full_name": "PAN Card",           "issuer": "Income Tax Dept — Govt. of India",   "fields": "Name, Father's Name, DOB, 10-char PAN",            "emoji": "💳"},
    "passport":        {"full_name": "Indian Passport",    "issuer": "Ministry of External Affairs",       "fields": "Name, DOB, Nationality, Passport No., Expiry",     "emoji": "📘"},
    "driving_license": {"full_name": "Driving License",    "issuer": "Regional Transport Office (RTO)",    "fields": "Name, DOB, Address, DL No., Vehicle Class",        "emoji": "🚗"},
}

def check_api_health():
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None

def call_predict(image_bytes, filename, threshold):
    try:
        r = requests.post(
            f"{API_URL}/predict",
            files={"file": (filename, image_bytes, "image/jpeg")},
            params={"threshold": threshold},
            timeout=30,
        )
        return (r.json(), None) if r.status_code == 200 else (None, r.json().get("detail", "Error"))
    except requests.exceptions.ConnectionError:
        return None, "❌ FastAPI not running.\nOpen a new terminal and run:\nuvicorn api:app --reload --port 8000"
    except Exception as e:
        return None, str(e)

def confidence_chart(scores):
    labels = [k.replace("_", " ").title() for k in scores]
    values = list(scores.values())
    colors = ["#3B82F6" if v == max(values) else "#1E3A5F" for v in values]
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker_color=colors,
        text=[f"{v:.1%}" for v in values], textposition="outside",
        textfont=dict(color="#94A3B8", family="JetBrains Mono", size=12),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=60, t=0, b=0), height=200,
        xaxis=dict(showgrid=False, showticklabels=False, range=[0, 1.15]),
        yaxis=dict(showgrid=False, tickfont=dict(color="#94A3B8", size=12, family="Space Grotesk")),
        bargap=0.35,
    )
    return fig

def main():
    if "run_classify"    not in st.session_state: st.session_state["run_classify"]    = False
    if "last_file_name"  not in st.session_state: st.session_state["last_file_name"]  = None

    st.markdown("""
    <div class="hero">
      <div class="hero-title">DocVerify AI 🪪</div>
      <div class="hero-sub">Indian Identity Document Classifier — Powered by Vision Transformer (ViT)</div>
      <br/>
      <span class="badge">ViT-Base-Patch16-224</span>
      <span class="badge">Hugging Face</span>
      <span class="badge">PyTorch</span>
      <span class="badge">Fine-tuned</span>
      <span class="api-badge">⚡ FastAPI Backend</span>
    </div>
    """, unsafe_allow_html=True)

    health = check_api_health()
    if health and health.get("model_loaded"):
        st.success(f"✅ API Online — Labels: {', '.join(health.get('labels', []))}")
    else:
        st.error("❌ FastAPI not running. Open a NEW terminal and run:\n```\nuvicorn api:app --reload --port 8000\n```")

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("#### Upload Document Image")
        uploaded = st.file_uploader("Drag & drop or browse", type=["jpg","jpeg","png"], label_visibility="collapsed")

        if uploaded and st.session_state["last_file_name"] != uploaded.name:
            st.session_state["run_classify"]   = False
            st.session_state["last_file_name"] = uploaded.name

        if uploaded:
            st.image(Image.open(uploaded), use_column_width=True)
            threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.6, 0.05,
                                  help="Predictions below this are marked 'uncertain'")
            if st.button("🔍 Classify Document", use_container_width=True):
                st.session_state["run_classify"] = True

    with col2:
        st.markdown("#### Classification Result")

        if not uploaded:
            st.markdown("""<div style="background:#0F172A;border:1px solid #1E3A5F;border-radius:12px;
                padding:48px;text-align:center;color:#334155;">
                <div style="font-size:3rem;margin-bottom:12px;">🪪</div>
                <div style="font-size:0.9rem;">Upload a document image to classify</div>
            </div>""", unsafe_allow_html=True)

        elif not st.session_state["run_classify"]:
            st.info("Click **Classify Document** to run the model.")

        else:
            with st.spinner("Calling API..."):
                uploaded.seek(0)
                result, error = call_predict(uploaded.read(), uploaded.name, threshold)

            if error:
                st.error(error)
            else:
                label      = result["label"]
                conf       = result["confidence"]
                inf_time   = result["inference_time_ms"]
                conf_class = "confidence-high" if conf >= 0.85 else ("confidence-med" if conf >= 0.6 else "confidence-low")

                st.markdown(f"""
                <div class="result-card">
                  <div style="font-size:0.7rem;text-transform:uppercase;letter-spacing:2px;color:#475569;margin-bottom:8px;">DETECTED DOCUMENT</div>
                  <div class="result-label">{label.replace('_',' ')}</div>
                  <div class="{conf_class}" style="font-size:1.1rem;font-weight:600;margin-top:8px;font-family:'JetBrains Mono',monospace;">
                    {conf:.1%} confidence
                  </div>
                  <div style="color:#475569;font-size:0.8rem;margin-top:6px;font-family:'JetBrains Mono',monospace;">
                    ⚡ {inf_time}ms inference
                  </div>
                </div>""", unsafe_allow_html=True)

                st.markdown("<br/>", unsafe_allow_html=True)
                st.markdown("**Score Breakdown**")
                st.plotly_chart(confidence_chart(result["all_scores"]),
                                use_container_width=True, config={"displayModeBar": False})

                if label in DOC_INFO:
                    info = DOC_INFO[label]
                    st.markdown(f"""
                    <div class="info-card">
                      <div style="font-size:0.7rem;text-transform:uppercase;letter-spacing:2px;color:#475569;margin-bottom:8px;">Document Details</div>
                      <div style="color:#E2E8F0;font-weight:600;margin-bottom:4px;">{info['emoji']} {info['full_name']}</div>
                      <div style="color:#64748B;font-size:0.85rem;">Issuer: {info['issuer']}</div>
                      <div style="color:#64748B;font-size:0.85rem;margin-top:4px;">Fields: {info['fields']}</div>
                    </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div class="metric-row">
      <div class="metric-card"><div class="metric-value">ViT-B/16</div><div class="metric-label">Architecture</div></div>
      <div class="metric-card"><div class="metric-value">86M</div><div class="metric-label">Parameters</div></div>
      <div class="metric-card"><div class="metric-value">4</div><div class="metric-label">Document Classes</div></div>
      <div class="metric-card"><div class="metric-value">224×224</div><div class="metric-label">Input Resolution</div></div>
    </div>""", unsafe_allow_html=True)

if __name__ == "__main__":
    main()
