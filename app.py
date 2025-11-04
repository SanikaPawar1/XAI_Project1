import streamlit as st
import pickle
import re
import nltk
import shap
import matplotlib.pyplot as plt
import math
from nltk.corpus import stopwords

# --- Page Config ---
st.set_page_config(page_title="Phishing Email Detector", page_icon="📧", layout="wide", initial_sidebar_state="collapsed")

# --- Custom CSS ---
st.markdown("""
<style>
/* Google Fonts */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=Space+Grotesk:wght@500;700&display=swap');

/* Light sky theme */
html, body, .stApp {
  height: 100%;
  background: #eef6ff; /* light sky */
  color: #111827;
  font-family: 'Inter', system-ui, -apple-system, Roboto, 'Helvetica Neue', Arial, sans-serif;
}
footer {visibility: hidden;}
@keyframes gradientShift {
  0% {background-position: 0% 50%}
  50% {background-position: 100% 50%}
  100% {background-position: 0% 50%}
}

/* Page width */
.page { max-width: 900px; margin: 1.6rem auto 2rem; padding: 0 1rem; }

/* Title */
.hero-title {
  font-family: 'Space Grotesk', 'Inter', sans-serif;
  font-size: 2.4rem;
  font-weight: 800;
  color: #111827;
  letter-spacing: 0.2px;
  text-align: center;
  display: inline-block;
  background: #dbeafe; /* soft highlight */
  padding: .55rem 1.1rem;
  border-radius: 14px;
  box-shadow: 0 8px 20px rgba(30,64,175,0.10);
}
.title-sub { color: #4b5563; font-size: 1.02rem; text-align: center; }

/* Section titles */
.section-title { color:#fff; font-weight:800; letter-spacing:.3px; margin: 1.2rem 0 .2rem; font-size:1.1rem; }

/* Remove decorative chips */

/* Text area - readable */
.stTextArea textarea {
  border-radius: 12px !important;
  border: 1px solid #e2e8f0 !important; /* slate-200 */
  background: #ffffff !important;
  box-shadow: none !important;
  color: #0f172a !important; /* slate-900 */
}
.stTextArea textarea:focus {
  outline: none !important;
  border: 1px solid #60a5fa !important; /* blue-400 focus */
}
.stTextArea textarea::placeholder { color: #64748b; }
label[for="✉️ Enter email content:"] { color: #111827; font-weight: 700; }

/* Primary CTA button */
.stButton>button {
  background: #2563eb;
  color: #ffffff;
  border: none;
  border-radius: 999px;
  padding: 0.75rem 1.2rem;
  font-weight: 700;
  letter-spacing: .3px;
  box-shadow: 0 8px 18px rgba(37,99,235,0.25);
}
.stButton>button:hover {
  transform: translateY(-1px);
  box-shadow: 0 12px 24px rgba(37,99,235,0.35);
}
.secondary-btn>button {
  background: rgba(255,255,255,0.16);
  color:#fff; border: 1px solid rgba(255,255,255,0.28);
  border-radius: 999px; font-weight:700; padding:.6rem 1rem;
}
.secondary-btn>button:hover { background: rgba(255,255,255,0.22); }

/* Result badges */
.result-phishing {
  background: #fef2f2;
  border-left: 6px solid #ef4444;
  padding: 1rem 1.25rem;
  border-radius: 12px;
  color: #991b1b;
  font-weight: 700;
  margin-top: 1.0rem;
}
.result-safe {
  background: #ecfdf5;
  border-left: 6px solid #10b981;
  padding: 1rem 1.25rem;
  border-radius: 12px;
  color: #065f46;
  font-weight: 700;
  margin-top: 1.0rem;
}

/* Top words simple styling */
.shap-word { font-weight: 700; color: #111827; }
.shap-value { font-weight: 600; float: right; color: #111827; }

/* Footer note */
.footer-note { color: rgba(255,255,255,0.85); font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)

# --- Load Model and TF-IDF ---
model = None
tfidf = None
try:
    with open("phishing_model.pkl", "rb") as file:
        model = pickle.load(file)
    with open("tfidf_vectorizer.pkl", "rb") as file:
        tfidf = pickle.load(file)
except FileNotFoundError:
    st.error("Model files not found. Please ensure 'phishing_model.pkl' and 'tfidf_vectorizer.pkl' exist in the project directory.")
except Exception as e:
    st.error(f"Failed to load model/vectorizer: {e}")

# --- Preprocessing ---
try:
    stop_words = set(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords')
    stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    words = [w for w in text.split() if w not in stop_words]
    return " ".join(words)

# --- UI Layout (creative, clean) ---
st.markdown("<div class='page'>", unsafe_allow_html=True)
st.markdown("<div class='hero-title'>Phishing Email Detection</div>", unsafe_allow_html=True)
st.markdown("<div class='title-sub'>Paste an email below and click <b>Analyze</b>. If it's phishing, we also show an explanation (XAI).</div>", unsafe_allow_html=True)

# Centered single-column layout
center = st.container()

# Init session state for input
if "email_text" not in st.session_state:
    st.session_state.email_text = ""

with center:
    user_input = st.text_area("✉️ Enter email content:", height=220, placeholder="Paste the email text here…", key="email_text")
    analyze_clicked = st.button("🔍 Analyze")
    # Live character counter
    char_count = len(st.session_state.email_text or "")
    st.caption(f"Characters: {char_count}")

if analyze_clicked:
    if user_input.strip():
        if model is None or tfidf is None:
            st.warning("Models are not loaded. Please add the required .pkl files and restart the app.")
        else:
            cleaned_input = clean_text(user_input)
            transformed_input = tfidf.transform([cleaned_input])
            prediction = model.predict(transformed_input)
            # Confidence estimation
            confidence = None
            try:
                if hasattr(model, "predict_proba"):
                    # Assume class 1 is phishing
                    confidence = float(model.predict_proba(transformed_input)[0][1])
                elif hasattr(model, "decision_function"):
                    score = float(model.decision_function(transformed_input)[0])
                    confidence = 1 / (1 + math.exp(-score))
            except Exception:
                confidence = None

            # --- Display Result ---
            if prediction[0] == 1:
                st.markdown("<div class='result-phishing'>⚠️ This looks like a <b>PHISHING</b> email!</div>", unsafe_allow_html=True)
                if confidence is not None:
                    st.progress(min(max(confidence, 0.0), 1.0), text=f"Phishing confidence: {confidence*100:.1f}%")
            else:
                st.markdown("<div class='result-safe'>✅ This email appears to be <b>SAFE</b>.</div>", unsafe_allow_html=True)
                if confidence is not None:
                    st.progress(min(max(1.0 - confidence, 0.0), 1.0), text=f"Safety confidence: {(1-confidence)*100:.1f}%")

            # --- Explanation (robust) — show only if phishing ---
            if prediction[0] == 1:
                try:
                    with st.spinner("Analyzing contributing words..."):
                        # Use a small neutral background for LinearExplainer to avoid sparse/shape issues
                        background = tfidf.transform([""])
                        explainer = shap.LinearExplainer(model, background, feature_perturbation="interventional")
                        shap_values = explainer.shap_values(transformed_input)
                        feature_names = tfidf.get_feature_names_out()

                        # shap_values may be 2D; pick first row
                        values_row = shap_values[0] if getattr(shap_values, "ndim", 2) > 1 else shap_values
                        shap_dict = dict(zip(feature_names, values_row.toarray().ravel() if hasattr(values_row, "toarray") else values_row))
                        top_words = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)[:10]

                    st.subheader("Top Contributing Words")
                    for word, value in top_words:
                        color = "#ff6b6b" if value > 0 else "#2ecc71"
                        st.markdown(f"<span class='shap-word' style='color:{color}'>{word}</span> <span class='shap-value'>{value:.4f}</span>", unsafe_allow_html=True)

                    # No bar chart per user request — keep the list only
                    
                    # Add a human-readable summary paragraph
                    raw_text = user_input.lower()
                    red_flags = [
                        "verify", "account", "suspend", "urgent", "click", "link", "login",
                        "password", "confirm", "immediately", "bank", "invoice", "otp", "unlock",
                        "security", "update", "expired", "closure"
                    ]
                    found_flags = sorted({w for w in red_flags if w in raw_text})
                    has_url = bool(re.search(r"https?://|www\\.", raw_text))
                    summary_bits = []
                    if found_flags:
                        summary_bits.append(f"contains high-risk terms like: {', '.join(found_flags[:6])}")
                    if has_url:
                        summary_bits.append("includes external links")
                    if not summary_bits and top_words:
                        summary_bits.append("uses wording that statistically aligns with phishing emails")
                    explanation_sentence = "This email is flagged because it " + " and ".join(summary_bits) + "."
                    st.write(explanation_sentence)
                except Exception as e:
                    st.info(f"Explanation is unavailable for this sample (details: {e}). The prediction above is still valid.")

            # How it works
            with st.expander("How it works"):
                st.markdown("""
                - We clean the text (lowercase, remove links and punctuation, drop stopwords).
                - We convert text to numbers using TF‑IDF and predict with your trained model.
                - We compute SHAP values to highlight words that pushed the prediction toward phishing or safe.
                - Positive SHAP (red) increases phishing likelihood; negative (green) supports safe.
                """)
    else:
        st.warning("⚠️ Please enter an email message before clicking 'Analyze'.")

st.markdown("</div>", unsafe_allow_html=True)

# Footer
st.markdown("<div style='text-align:center;margin-top:10px' class='footer-note'>Made with ❤️ using Streamlit</div>", unsafe_allow_html=True)
