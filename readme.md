GPT Next-Word Prediction (From Scratch)

A GPT-style Transformer language model implemented from scratch using PyTorch, designed for learning how next-token prediction, Transformers, and text generation work internally.

This project focuses on understanding and implementation, not on using high-level abstractions.

📌 Overview

This repository contains a complete pipeline for training a decoder-only Transformer to perform next-word (next-token) prediction on plain text data.

The project covers:

Tokenization

Dataset batching

Transformer model architecture

Training loop

Autoregressive text generation

Streamlit demo for interactive generation

All components are implemented manually to ensure conceptual clarity.

🏗️ Project Structure
GPT_NEXT_WORD/
│
├── data/
│   ├── train.txt            # Training text corpus
│   └── vocab.json           # Tokenizer vocabulary (created after training)
│
├── notebooks/
│   └── exploration.ipynb    # Dataset inspection & preprocessing
│
├── tokenizer.py             # Tokenizer (text ↔ token IDs)
├── model.py                 # GPT-style Transformer model
├── train.py                 # Dataset, batching, and training loop
├── generate.py              # Autoregressive text generation
├── app.py                   # Streamlit demo application
│
└── README.md


Note:
vocab.json and model.pt are generated only after training is completed.

🎯 Project Goals

Understand next-token prediction

Implement Transformer self-attention from scratch

Learn how language models are trained

Implement autoregressive text generation

Build an end-to-end NLP system without shortcuts

🔤 Tokenizer

Word-level tokenizer (intentionally simple for learning)

Special tokens:

<pad> – padding

<eos> – end of text

<unk> – unknown token

Responsibilities:

Build vocabulary from training data

Encode text → token IDs

Decode token IDs → text

Save and load vocabulary

📚 Dataset & Batching

The entire dataset is treated as one continuous token stream

Training samples are created using a sliding window

One extra token is used so every input token has a valid target

Padding is applied only when required

Padding tokens are ignored during loss computation

This batching strategy follows the same principle used in GPT-style models.

🧠 Model Architecture

The model is a decoder-only Transformer, consisting of:

Token embedding layer

Multiple Transformer blocks:

Multi-Head Self-Attention

Feed-Forward Network

Residual connections

Layer Normalization

Final linear layer for next-token logits

The model is trained autoregressively.

🏋️ Training

Training is handled by train.py.

What training does

Builds tokenizer vocabulary from data/train.txt

Creates sliding-window batches

Trains the Transformer using next-token prediction

Saves:

model.pt (trained weights)

vocab.json (tokenizer vocabulary)

Run training
python train.py


Example output:

Epoch 1 | Loss: 7.82
Epoch 2 | Loss: 6.91
Epoch 3 | Loss: 6.20
Model saved as model.pt

✍️ Text Generation

Text generation is autoregressive:

Encode prompt text

Predict next token

Append token to input

Repeat until <eos> or max length

Supported sampling methods:

Temperature sampling

Top-p (nucleus sampling)

Generation logic is implemented in generate.py.

🌐 Streamlit Demo

After training, launch the interactive demo:

streamlit run app.py


The app allows:

Entering a prompt

Adjusting temperature and top-p

Generating text in real time

⚙️ Requirements
pip install torch streamlit


Designed to run fully on CPU

No GPU required
📖 Learning Outcomes

By completing this project, you will understand:

How GPT-style models are trained

Why next-token prediction works

How self-attention operates

How autoregressive text generation works

How to build an NLP pipeline end-to-end

📄 License

This project is intended for educational purposes.