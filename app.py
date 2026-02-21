import streamlit as st
import torch
from tokenizer import Tokenizer
from model import GPTLanguageModel
from generate import generate_text

# -----------------------------
# Load model and tokenizer (cached)
# -----------------------------
@st.cache_resource
def load_model_and_tokenizer():
    tokenizer = Tokenizer()
    tokenizer.load("data/vocab.json")

    # MUST MATCH TRAINING CONFIG
    model = GPTLanguageModel(
        vocab_size=tokenizer.vocab_size,
        embed_dim=64,        # same as train.py
        num_heads=2,         # same as train.py
        ff_hidden_dim=128,   # same as train.py
        num_layers=2,        # same as train.py
    )

    model.load_state_dict(torch.load("model.pt", map_location="cpu"))
    model.eval()

    return model, tokenizer


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(
    page_title="GPT Next-Word Generator",
    layout="centered"
)

st.title("🧠 GPT Next-Word Prediction Demo")
st.write("A Transformer language model trained from scratch.")

# Load model
model, tokenizer = load_model_and_tokenizer()

# User input
prompt = st.text_area(
    "Enter prompt text:",
    height=120,
    placeholder="The meaning of life is"
)

# Generation controls
col1, col2, col3 = st.columns(3)

with col1:
    max_tokens = st.slider("Max tokens", 10, 100, 40)

with col2:
    temperature = st.slider("Temperature", 0.1, 1.5, 0.8, step=0.1)

with col3:
    top_p = st.slider("Top-p", 0.1, 1.0, 0.9, step=0.05)

# Generate button
if st.button("Generate"):
    if prompt.strip() == "":
        st.warning("Please enter some text.")
    else:
        with st.spinner("Generating..."):
            output = generate_text(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )

        st.subheader("Generated Text")
        st.write(output)