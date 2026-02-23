import streamlit as st
import pickle
import re
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# -------------------------
# Load Saved Model (Cached)
# -------------------------
@st.cache_resource
def load_model():
    model = pickle.load(open("model.pkl", "rb"))
    vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
    return model, vectorizer

model, vectorizer = load_model()

# -------------------------
# Text Cleaning Setup
# -------------------------
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="AI Emotion Detector", page_icon="🎭")

st.title("🎭 AI Emotion Detector")
st.markdown("### Enter text below to analyze emotion")

user_input = st.text_area("Your Text Here")

if st.button("Analyze Emotion"):

    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        cleaned = clean_text(user_input)
        vector = vectorizer.transform([cleaned])

        prediction = model.predict(vector)[0]
        probabilities = model.predict_proba(vector)[0]

        st.success(f"Predicted Emotion: {prediction}")

        st.subheader("Confidence Scores")

        # Create DataFrame for chart
        df = pd.DataFrame({
            "Emotion": model.classes_,
            "Confidence": probabilities
        })

        st.bar_chart(df.set_index("Emotion"))

        # Show exact percentage values
        for emotion, prob in zip(model.classes_, probabilities):
            st.write(f"{emotion} : {round(prob * 100, 2)}%")
