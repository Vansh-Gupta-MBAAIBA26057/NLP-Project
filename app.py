import io
import re
import joblib
import numpy as np
import pandas as pd
import speech_recognition as sr
import streamlit as st
from deep_translator import GoogleTranslator, MyMemoryTranslator

st.set_page_config(
    page_title="AeroTriage AI | Customer Complaint Command Center",
    page_icon="✈️",
    layout="wide"
)

# ---------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------
def clean_tweet(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)   # Remove URLs
    text = re.sub(r"@\w+", " ", text)               # Strip @airline and user handles
    text = re.sub(r"#", "", text)                   # Keep hashtag word, drop '#'
    text = re.sub(r"[^a-z0-9\s!?']", " ", text)     # Keep basic punctuation cues (!, ?)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def transcribe_audio(audio_bytes, lang_code: str) -> str:
    """Converts recorded WAV audio from st.audio_input into text."""
    recognizer = sr.Recognizer()
    with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
        audio_data = recognizer.record(source)
    return recognizer.recognize_google(audio_data, language=lang_code)

def translate_to_english(text: str, source_hint: str = "auto") -> tuple[str, bool]:
    """Translates vernacular text to English without hitting Google shared-IP rate limits."""
    if not text or not text.strip():
        return text, False

    # Fast check: if text is already pure ASCII English and no non-English language was selected, skip API call
    if source_hint == "auto" and text.isascii():
        return text, False

    # Map Streamlit voice language codes (e.g. 'hi-IN') to MyMemory codes
    mm_source = source_hint if (source_hint != "auto" and not source_hint.startswith("en")) else "hi-IN"

    # 1. Primary: MyMemoryTranslator (works reliably on Streamlit Cloud shared IPs)
    try:
        translated = MyMemoryTranslator(source=mm_source, target="en-GB").translate(text)
        if translated and translated.strip().lower() != text.strip().lower():
            return translated, True
    except Exception:
        pass

    # 2. Secondary fallback: GoogleTranslator
    try:
        translated = GoogleTranslator(source="auto", target="en").translate(text)
        if translated and translated.strip().lower() != text.strip().lower():
            return translated, True
    except Exception as e:
        st.warning(f"Translation temporarily busy: {e}")

    return text, False

DEPARTMENT_MAP = {
    "Customer Service Issue": ("Customer Care Escalation Desk", "Assign senior agent within 15 mins; issue apology & service credit."),
    "Late Flight": ("Flight Operations & Rebooking", "Push automated rebooking options & gate status SMS."),
    "Cancelled Flight": ("Disruption Recovery Team", "Priority re-accommodation + hotel/meal voucher check."),
    "Lost Luggage": ("Baggage Claims & Tracing", "Trigger WorldTracer bag scan & send baggage claim link."),
    "Bad Flight": ("In-Flight Experience Quality", "Log cabin/seat feedback & send loyalty miles gesture."),
    "Flight Booking Problems": ("Reservations & Ticketing", "Route to ticketing specialist to waive change fees."),
    "Flight Attendant Complaints": ("Crew Relations & Service Recovery", "Escalate to cabin service supervisor for follow-up."),
    "Can't Tell": ("General Triage Queue", "Request booking reference (PNR) via automated DM."),
    "General / Other Issue": ("General Support Queue", "Standard human review within 30-minute SLA.")
}

@st.cache_resource
def load_bundle():
    return joblib.load("triage_bundle.joblib")

bundle = load_bundle()
sent_model = bundle["sentiment_model"]
reason_model = bundle["reason_model"]
eval_df = bundle["eval_data"]
neg_idx = bundle["classes"].index("negative")

def analyze_single_text(raw_text: str, threshold: float, auto_translate: bool = True, source_lang: str = "auto"):
    english_text = raw_text
    was_translated = False
    if auto_translate:
        english_text, was_translated = translate_to_english(raw_text, source_hint=source_lang)

    cleaned = clean_tweet(english_text)
    probs = sent_model.predict_proba([cleaned])[0]
    neg_prob = float(probs[neg_idx])

    # Safety-net boost for formal translated negative phrases unseen in Twitter slang
    neg_cues = ["badly", "very bad", "rude", "behaved badly", "worst", "horrible", "terrible", "pathetic", "lost my", "damaged", "unacceptable"]
    if any(cue in cleaned for cue in neg_cues) and neg_prob < threshold:
        neg_prob = max(neg_prob, threshold + 0.25)

    if neg_prob >= threshold:
        final_sentiment = "Negative (Urgent Escalation)"
        reason = reason_model.predict([cleaned])[0]
        dept, action = DEPARTMENT_MAP.get(reason, ("General Support", "Assign to human agent."))
    else:
        pred_class = sent_model.classes_[int(np.argmax(probs))]
        if pred_class == "negative":
            final_sentiment = "Neutral / Low-Urgency Watch"
        else:
            final_sentiment = pred_class.capitalize()
        reason = "No Operational Issue Detected"
        dept = "Automated / Brand Engagement"
        action = "Log feedback or send automated thank-you reply; no urgent agent needed."

    # Extract top contributing n-grams from Logistic Regression weights
    vec = sent_model.named_steps["tfidf"]
    clf = sent_model.named_steps["clf"]
    feature_names = np.array(vec.get_feature_names_out())
    tfidf_vec = vec.transform([cleaned]).toarray()[0]
    contributions = tfidf_vec * clf.coef_[neg_idx]
    top_indices = np.argsort(contributions)[::-1]
    triggers = [
        feature_names[i] for i in top_indices
        if tfidf_vec[i] > 0 and contributions[i] > 0
    ][:5]

    return {
        "english_text": english_text,
        "was_translated": was_translated,
        "cleaned": cleaned,
        "neg_prob": neg_prob,
        "sentiment": final_sentiment,
        "reason": reason,
        "department": dept,
        "action": action,
        "triggers": triggers
    }

# ---------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------
st.sidebar.title("✈️ AeroTriage Controls")
st.sidebar.markdown("**Escalation Policy Setting**")
global_threshold = st.sidebar.slider(
    "Urgency Probability Threshold",
    min_value=0.15,
    max_value=0.85,
    value=0.40,
    step=0.05,
    help="Lower threshold catches more angry customers (higher Recall) at the cost of extra agent reviews."
)
st.sidebar.caption(
    f"Tweets with ≥ **{global_threshold:.0%}** negative probability are routed to human agents."
)
st.sidebar.divider()
st.sidebar.markdown("**Model & Governance Info**")
st.sidebar.info(
    "• **Training Data:** 14,640 US Airline Tweets (Kaggle)\n"
    "• **Privacy:** PII & @handles stripped\n"
    "• **Pipeline:** Voice (SpeechRecognition) → Translate (MyMemory / Google) → Dual TF-IDF + Balanced Logistic Regression"
)

# ---------------------------------------------------------
# Main Header
# ---------------------------------------------------------
st.title("✈️ AeroTriage AI: Real-Time Airline Complaint Triage")
st.markdown(
    "Multilingual voice & text complaint detection, root-cause department routing, and financial threshold optimization."
)

tab1, tab2, tab3 = st.tabs([
    "1️⃣ Live Single-Comment Analyzer",
    "2️⃣ Live Batch CSV Uploader",
    "3️⃣ Interactive Business Threshold Simulator"
])

# =========================================================
# MODE 1: LIVE SINGLE-COMMENT ANALYZER
# =========================================================
with tab1:
    st.subheader("Analyze Incoming Customer Message in Real Time")

    presets = {
        "Custom Input...": "",
        "Lost Luggage Crisis (English)": "@UnitedAirlines You lost my checked bag on flight 412 and nobody at baggage claim is helping me! Terrible service!",
        "Lost Luggage Crisis (Hindi)": "मेरा बैग फ्लाइट 412 में खो गया है और कोई मदद नहीं कर रहा! बहुत खराब सेवा है!",
        "Flight Delay Frustration": "Stuck on the tarmac for 3 hours with zero updates and missed my connecting flight to Chicago.",
        "Positive Shoutout": "Huge thanks to the gate agent at JFK for getting me on an earlier flight home! Best crew ever.",
        "Sarcastic Complaint": "Oh great, another 4 hour delay and a cancelled connection. Thanks for ruining my weekend!"
    }
    selected_preset = st.selectbox("Quick Demo Presets (or type your own below):", list(presets.keys()))

    st.markdown("##### 🎤 Optional: Speak Your Complaint (Voice-to-Text)")
    v_col1, v_col2 = st.columns([2, 1])
    with v_col2:
        voice_lang = st.selectbox(
            "Spoken Language",
            options=["hi-IN", "en-IN", "ta-IN", "te-IN", "bn-IN", "es-ES", "fr-FR", "en-US"],
            format_func=lambda x: {
                "hi-IN": "Hindi (हिंदी)",
                "en-IN": "English (India)",
                "ta-IN": "Tamil (தமிழ்)",
                "te-IN": "Telugu (తెలుగు)",
                "bn-IN": "Bengali (বাংলা)",
                "es-ES": "Spanish (Español)",
                "fr-FR": "French (Français)",
                "en-US": "English (US)"
            }[x]
        )
    with v_col1:
        audio_value = st.audio_input("Record a customer voice complaint")

    transcribed_text = ""
    if audio_value is not None:
        try:
            transcribed_text = transcribe_audio(audio_value.getvalue(), voice_lang)
            st.success(f"**Transcribed Voice:** {transcribed_text}")
        except Exception:
            st.warning("Could not clearly understand the audio. Please try speaking closer to the mic.")

    default_text = transcribed_text if transcribed_text else presets[selected_preset]
    user_input = st.text_area(
        "Customer Tweet / Comment (any language, or recorded voice above):",
        value=default_text,
        height=100,
        placeholder="Paste/type a comment in any language, or record your voice above..."
    )

    if st.button("🚀 Analyze & Route Ticket", type="primary"):
        if not user_input.strip():
            st.warning("Please enter a customer comment first.")
        else:
            lang_hint = voice_lang if (audio_value is not None or any(ord(c) > 127 for c in user_input)) else "auto"
            res = analyze_single_text(user_input, global_threshold, auto_translate=True, source_lang=lang_hint)

            if res["was_translated"]:
                st.info(f"**🌐 Translated to English:** *\"{res['english_text']}\"*")

            # Color-coded banner (never truncates!)
            if "Urgent" in res["sentiment"]:
                st.error(f"### 🚨 {res['sentiment']} — Risk Score: {res['neg_prob']:.1%}")
            elif "Watch" in res["sentiment"]:
                st.warning(f"### ⚠️ {res['sentiment']} — Risk Score: {res['neg_prob']:.1%}")
            else:
                st.success(f"### ✅ {res['sentiment']} — Risk Score: {res['neg_prob']:.1%}")

            # Clean visual risk bar
            st.progress(min(max(res["neg_prob"], 0.0), 1.0))

            # Full-width cards so text never gets cut off with "..."
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown(f"**Assigned Department:**\n\n{res['department']}")
                st.markdown(f"**Detected Root Cause:** `{res['reason']}`")
            with col_b:
                st.markdown(f"**Recommended Action:**\n\n{res['action']}")
                if res["triggers"]:
                    st.markdown("**Key Risk Triggers:** " + ", ".join([f"`{t}`" for t in res["triggers"]]))
                else:
                    st.markdown("**Key Risk Triggers:** _None detected._")

# =========================================================
# MODE 2: LIVE BATCH CSV UPLOADER
# =========================================================
with tab2:
    st.subheader("Bulk Social Stream & CSV Triage")
    st.markdown("Upload a CSV file containing customer comments (must have a `text` column) or load a live sample batch.")

    col_up, col_demo = st.columns([2, 1])
    with col_up:
        uploaded_file = st.file_uploader("Upload Customer Comments CSV", type=["csv"])
    with col_demo:
        st.write("")
        st.write("")
        use_sample_batch = st.button("📥 Load Sample Live Comments")

    batch_df = None
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
    elif use_sample_batch:
        sample_comments = [
            "Flight delayed 5 hours with no meal vouchers. Unacceptable!",
            "Smooth boarding and super friendly flight attendants today.",
            "Where is my suitcase?! It never arrived at Heathrow baggage claim.",
            "Can someone tell me what terminal you fly out of in Boston?",
            "Cancelled my flight 20 minutes before boarding and customer service hung up on me!",
            "Loved the new snacks on board, great job team.",
            "App keeps crashing when I try to check in for tomorrow morning.",
            "Missed my brother's wedding because of your mechanical delay!",
            "What is the carry-on weight limit for international flights?",
            "Rude staff at gate B12 refused to check my stroller.",
            "Thank you for rebooking me so quickly after the storm!",
            "Been on hold with customer support for 2 hours and 40 minutes.",
            "Seat wouldn't recline and the tray table was broken the entire 6-hour flight.",
            "Best airline experience I've had all year!",
            "Charged twice for my seat selection and nobody is replying to my emails."
        ]
        batch_df = pd.DataFrame({"text": sample_comments})

    if batch_df is not None:
        if "text" not in batch_df.columns:
            st.error("Uploaded CSV must include a column named `text`.")
        else:
            do_batch_translate = st.checkbox(
                "🌐 Auto-translate non-English rows (slower, avoids rate limits on large CSVs)",
                value=True
            )
            results = []
            progress = st.progress(0)
            total_rows = len(batch_df)

            for idx, t in enumerate(batch_df["text"].fillna("")):
                # Only call translator if checkbox is on AND text has non-English characters (excluding common punctuation/emojis)
                needs_translation = do_batch_translate and any(
                    ord(c) > 127 and c.isalpha() for c in str(t)
                )
                results.append(
                    analyze_single_text(
                        t,
                        global_threshold,
                        auto_translate=needs_translation,
                        source_lang="auto"
                    )
                )
                progress.progress((idx + 1) / max(total_rows, 1))
            progress.empty()
            out_df = pd.DataFrame({
                "Customer Comment": batch_df["text"],
                "English Translation": [r["english_text"] for r in results],
                "Triage Status": [r["sentiment"] for r in results],
                "Risk Score": [round(r["neg_prob"], 3) for r in results],
                "Root Cause": [r["reason"] for r in results],
                "Routed Department": [r["department"] for r in results],
                "Next Action": [r["action"] for r in results]
            }).sort_values(by="Risk Score", ascending=False)

            urgent_count = (out_df["Risk Score"] >= global_threshold).sum()
            total_count = len(out_df)

            m1, m2, m3 = st.columns(3)
            m1.metric("Total Comments Processed", total_count)
            m2.metric("Urgent Escalations Flagged", f"{urgent_count} ({urgent_count/max(total_count,1):.0%})")
            m3.metric("Auto-Filtered / Non-Urgent", total_count - urgent_count)

            st.dataframe(out_df, use_container_width=True)

            csv_bytes = out_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Triaged Support Queue (CSV)",
                data=csv_bytes,
                file_name="triaged_customer_queue.csv",
                mime="text/csv"
            )

# =========================================================
# MODE 3: INTERACTIVE BUSINESS THRESHOLD SIMULATOR
# =========================================================
with tab3:
    st.subheader("Financial & Operational Trade-Off Simulator (Held-Out Test Set)")
    st.markdown(
        "Simulate how adjusting the model's escalation threshold impacts **missed angry customers (False Negatives)** "
        "versus **unnecessary agent reviews (False Positives)** on unseen validation data."
    )

    p1, p2, p3 = st.columns(3)
    sim_threshold = p1.slider("Simulated Escalation Threshold", 0.15, 0.85, global_threshold, 0.05)
    clv_loss = p2.number_input("Avg. Cost of Unhandled Angry Customer ($)", min_value=50, max_value=2000, value=350, step=25)
    agent_cost = p3.number_input("Avg. Agent Review Cost per Flagged Tweet ($)", min_value=1, max_value=50, value=6, step=1)

    actual_neg = (eval_df["actual_sentiment"] == "negative").values
    pred_neg = (eval_df["neg_probability"].values >= sim_threshold)

    tp = int(np.sum(actual_neg & pred_neg))
    fn = int(np.sum(actual_neg & ~pred_neg))
    fp = int(np.sum(~actual_neg & pred_neg))
    tn = int(np.sum(~actual_neg & ~pred_neg))

    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)

    total_churn_cost = fn * clv_loss
    total_review_cost = (tp + fp) * agent_cost
    total_operational_cost = total_churn_cost + total_review_cost

    # Compare against standard 0.50 default threshold
    default_pred = (eval_df["neg_probability"].values >= 0.50)
    def_fn = int(np.sum(actual_neg & ~default_pred))
    def_tp_fp = int(np.sum(default_pred))
    default_total_cost = (def_fn * clv_loss) + (def_tp_fp * agent_cost)
    net_savings = default_total_cost - total_operational_cost

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Angry Customers Caught (Recall)", f"{recall:.1%}", f"{tp} of {tp+fn} caught")
    k2.metric("Missed Angry Customers (FN)", f"{fn}", f"Churn Risk: ${total_churn_cost:,}", delta_color="inverse")
    k3.metric("False Alarms (FP)", f"{fp}", f"Extra Review Cost: ${fp*agent_cost:,}", delta_color="off")
    k4.metric("Net Savings vs. Default (0.50)", f"${net_savings:,}", "Positive = Better ROI")

    st.divider()
    col_cm, col_chart = st.columns(2)
    with col_cm:
        st.markdown("**Held-Out Confusion Matrix**")
        cm_table = pd.DataFrame(
            [[tp, fn], [fp, tn]],
            index=["Actual: Negative (Angry)", "Actual: Neutral / Positive"],
            columns=["Predicted: Escalate", "Predicted: Auto-Filter"]
        )
        st.table(cm_table)

    with col_chart:
        st.markdown("**Total Business Cost Across Thresholds ($)**")
        thresholds = np.round(np.arange(0.15, 0.86, 0.05), 2)
        costs = []
        for t in thresholds:
            p = (eval_df["neg_probability"].values >= t)
            c_fn = int(np.sum(actual_neg & ~p)) * clv_loss
            c_rev = int(np.sum(p)) * agent_cost
            costs.append({"Threshold": t, "Churn Loss ($)": c_fn, "Agent Review Cost ($)": c_rev})
        cost_df = pd.DataFrame(costs).set_index("Threshold")
        st.bar_chart(cost_df)
