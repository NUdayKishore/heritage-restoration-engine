import streamlit as st, cv2, numpy as np, pandas as pd
from PIL import Image
import matplotlib.pyplot as plt, plotly.graph_objects as go
import google.generativeai as genai
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet
import tempfile

# ---- CONFIG ----
genai.configure(api_key="YOUR_API_KEY")
model = genai.GenerativeModel("gemini-pro")
st.set_page_config(layout="wide")

# ---- SESSION ----
if "user" not in st.session_state:
    st.session_state.user = None
if "history" not in st.session_state:
    st.session_state.history = []

# ---- LOGIN ----
if not st.session_state.user:
    st.title("🔐 Login")
    u = st.text_input("Username")
    if st.button("Login") and u:
        st.session_state.user = u
        st.rerun()
    st.stop()

# ---- STYLE ----
st.markdown("""
<style>
.stApp {background: linear-gradient(135deg,#141E30,#243B55); color:white;}
.block-container {background: rgba(255,255,255,0.08); padding:25px; border-radius:20px;}
h1 {text-align:center; color:#00FFD1;}
.card {background: rgba(255,255,255,0.1); padding:20px; border-radius:15px; margin-bottom:20px;}
</style>
""", unsafe_allow_html=True)

st.markdown("<h1>🏛 Heritage Restoration Engine</h1>", unsafe_allow_html=True)

# ---- GLOBAL INPUT ----
file = st.file_uploader("Upload Artifact", type=["jpg","png"])
img, restored, emo = None, None, "neutral"

if file:
    img = np.array(Image.open(file))

# ---- FUNCTIONS ----
def detect_damage(img):
    return cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 100, 200)

def restore(img):
    up = cv2.resize(img, None, fx=1.5, fy=1.5)
    blur = cv2.GaussianBlur(up,(5,5),0)
    sharp = cv2.addWeighted(up,1.5,blur,-0.5,0)
    return cv2.fastNlMeansDenoisingColored(sharp,None,10,10,7,21)

def kpi(val):
    return go.Figure(go.Indicator(
        mode="gauge+number",
        value=val,
        title={'text': "Restoration Score"},
        gauge={'axis': {'range':[0,100]}, 'bar': {'color': "#00FFD1"}}
    ))

def generate_report():
    try:
        res = model.generate_content("Explain the history and restoration of an artifact.")
        return getattr(res, "text", "No response")
    except:
        return "⚠️ API Error"

def create_pdf(text, img):
    path = tempfile.mktemp(".pdf")
    doc = SimpleDocTemplate(path)
    styles = getSampleStyleSheet()

    tmp = tempfile.mktemp(".jpg")
    cv2.imwrite(tmp, img)

    doc.build([
        Paragraph("Heritage Report", styles["Title"]),
        Paragraph(text, styles["BodyText"]),
        RLImage(tmp, width=300, height=200)
    ])
    return path

# ---- TABS ----
tabs = st.tabs(["📤 Upload","🧠 Restore","📊 Analytics","📄 Report","📜 History"])

# ---- UPLOAD ----
with tabs[0]:
    if img is not None:
        st.image(img, caption="Original Image")

# ---- RESTORE ----
with tabs[1]:
    if img is not None:
        mask = detect_damage(img)
        restored = restore(img)

        c1,c2,c3 = st.columns(3)
        c1.image(img, caption="Original")
        c2.image(mask, caption="Damage")
        c3.image(restored, caption="Restored")

# ---- ANALYTICS ----
with tabs[2]:
    if img is not None:
        df = pd.DataFrame({"Stage":["Original","Restored"],"Score":[40,90]})
        st.dataframe(df)
        st.plotly_chart(kpi(90))
        st.bar_chart(df.set_index("Stage"))

# ---- REPORT ----
with tabs[3]:
    if img is not None:
        report = generate_report()
        st.write(report)

        pdf = create_pdf(report, restored if restored is not None else img)
        with open(pdf, "rb") as f:
            st.download_button("📄 Download PDF", f, file_name="report.pdf")

        st.session_state.history.append(report)

# ---- HISTORY ----
with tabs[4]:
    for i, h in enumerate(st.session_state.history):
        st.write(f"{i+1}. {h}")
