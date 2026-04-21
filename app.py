import streamlit as st
import json
import random
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="IT Support Chatbot", page_icon="💻", layout="centered")

# =========================
# LOAD & TRAIN MODEL
# =========================
@st.cache_resource
def load_model():
    with open("intents_it.json") as file:
        data = json.load(file)

    sentences = []
    labels = []
    responses = {}

    for intent in data['intents']:
        for pattern in intent['patterns']:
            sentences.append(pattern)
            labels.append(intent['tag'])
        responses[intent['tag']] = intent['responses']

    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(sentences)

    model = LogisticRegression(max_iter=200)
    model.fit(X, labels)

    return vectorizer, model, responses

vectorizer, model, responses = load_model()

# =========================
# SESSION STATES
# =========================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "troubleshoot" not in st.session_state:
    st.session_state.troubleshoot = {
        "active": False,
        "step": 0,
        "issue": None
    }

if "awaiting_resolution" not in st.session_state:
    st.session_state.awaiting_resolution = False

# =========================
# RESPONSE FUNCTION
# =========================
def get_response(user_input):
    user_input = user_input.lower()
    state = st.session_state.troubleshoot

    # =========================
    # FINAL RESOLUTION CHECK
    # =========================
    if st.session_state.awaiting_resolution:
        if "yes" in user_input:
            st.session_state.awaiting_resolution = False
            return "✅ Great! Your issue is resolved."

        elif "no" in user_input:
            st.session_state.awaiting_resolution = False
            return """❌ **Sorry to hear that your issue is not resolved.**

Please contact IT support for further assistance:

📞 **Phone:** +91 98765 43210  
📧 **Email:** support@company.com  
"""
        else:
            return "Please reply with 'yes' or 'no'."

    # =========================
    # WIFI TROUBLESHOOTING FLOW
    # =========================
    if state["active"]:

        if state["step"] == 0:
            if "yes" in user_input:
                state["step"] = 1
                return "Step 2: Restart your router. Done? (yes/no)"
            elif "no" in user_input:
                return "Please turn ON your router and reply 'yes'."
            else:
                return "Please reply with 'yes' or 'no'."

        elif state["step"] == 1:
            if "yes" in user_input:
                state["step"] = 2
                return "Step 3: Reconnect to WiFi. Done? (yes/no)"
            elif "no" in user_input:
                return "Please restart your router and reply 'yes'."
            else:
                return "Please reply with 'yes' or 'no'."

        elif state["step"] == 2:
            state["active"] = False
            st.session_state.awaiting_resolution = True
            return "👉 Is your issue resolved? (yes/no)"

    # =========================
    # ML MODEL PREDICTION
    # =========================
    X_test = vectorizer.transform([user_input])
    probs = model.predict_proba(X_test)
    confidence = max(probs[0])
    tag = model.classes_[probs[0].argmax()]

    # =========================
    # LOW CONFIDENCE HANDLING
    # =========================
    if confidence < 0.5:
        return "🤔 I'm not sure I understood. Can you describe your issue more clearly?"

    # =========================
    # TRIGGER WIFI FLOW
    # =========================
    if tag == "wifi_issue":
        st.session_state.troubleshoot = {
            "active": True,
            "step": 0,
            "issue": "wifi"
        }
        return "Step 1: Is your router ON? (yes/no)"

    # =========================
    # NORMAL RESPONSE + RESOLUTION CHECK
    # =========================
    reply = random.choice(responses[tag])
    st.session_state.awaiting_resolution = True

    return reply + "\n\n👉 Is your issue resolved? (yes/no)"


# =========================
# UI
# =========================
st.markdown("<h1 style='text-align: center;'>💻 IT Support Chatbot</h1>", unsafe_allow_html=True)

# Clear Chat Button
if st.button("🧹 Clear Chat"):
    st.session_state.messages = []
    st.session_state.awaiting_resolution = False
    st.session_state.troubleshoot = {"active": False, "step": 0, "issue": None}
    st.rerun()

# Display chat
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Input
user_input = st.chat_input("Describe your IT issue...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    response = get_response(user_input)

    with st.chat_message("assistant"):
        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})