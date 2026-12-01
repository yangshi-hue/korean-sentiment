# Path tools, so the app finds the model folder no matter where you run it from.
from pathlib import Path

# Streamlit builds the web page. torch runs the model.
import streamlit as st
import torch

# Hugging Face classes that load the tokenizer and the trained model.
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# The folder with your fine-tuned model: <project>/models/kcbert-nsmc-final
MODEL_DIR = Path(__file__).parent / "models" / "kcbert-nsmc-final"


# @st.cache_resource loads the model only once and reuses it.
# Without this, the model would reload (about 10 seconds) every time you click a button.
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
    model.eval()  # prediction mode, not training mode
    return tokenizer, model


# Takes a review and returns the probability that it is positive (0.0 to 1.0).
def predict(text, tokenizer, model):
    # Turn the text into tokens, the same way as during training.
    inputs = tokenizer(text, truncation=True, max_length=128, return_tensors="pt")
    # no_grad: we are only predicting, so skip the training bookkeeping.
    with torch.no_grad():
        logits = model(**inputs).logits
    # softmax turns the two scores into probabilities. Index 1 is "positive".
    return torch.softmax(logits, dim=1)[0][1].item()


# ---- The web page ----
st.title("Korean Movie Review Sentiment")
st.write("Type a Korean movie review and the model will predict if it is positive or negative.")

# Load the model (fast after the first time).
tokenizer, model = load_model()

# A text box with an example already filled in.
review = st.text_area("Review", value="정말 재밌었어요", height=120)

# When the button is clicked, run the prediction.
if st.button("Analyze"):
    if not review.strip():
        st.warning("Please type a review first.")
    else:
        p_positive = predict(review, tokenizer, model)
        if p_positive > 0.5:
            st.success(f"Positive ({p_positive:.0%} confident)")
        else:
            st.error(f"Negative ({1 - p_positive:.0%} confident)")
        # A bar showing how positive the model thinks the review is.
        st.progress(p_positive)

st.caption("Model: KcBERT fine-tuned on NSMC (90.5% test accuracy). It can be overconfident on mixed reviews.")