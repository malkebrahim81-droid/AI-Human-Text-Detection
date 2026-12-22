"""Real-time client: AI-generated vs human text detection (ALBERT).

Run:  python realtime_client.py   then open http://127.0.0.1:7860
"""
import os
import time
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = os.getenv("MODEL_DIR", str(Path(__file__).parent / "models" / "albert"))
MAX_LENGTH = 256  # same value as in the training notebook (albert.ipynb)
MIN_WORDS = 5     # very short inputs give unreliable predictions

# The model is loaded once at startup
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device).eval()
NAMES = {"HUMAN": "Human", "AI_GENERATED": "AI-generated"}


def predict(text):
    words = len(text.split())
    if words < MIN_WORDS:
        return None, f"Keep typing... (at least {MIN_WORDS} words)"

    start = time.perf_counter()
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)
    with torch.inference_mode():
        probs = model(**enc.to(device)).logits.softmax(-1)[0].tolist()
    ms = (time.perf_counter() - start) * 1000

    scores = {NAMES.get(model.config.id2label[i], model.config.id2label[i]): p
              for i, p in enumerate(probs)}
    info = f"{words} words | {ms:.0f} ms | {device}"
    if len(tokenizer(text, verbose=False)["input_ids"]) > MAX_LENGTH:
        info += f" | only the first {MAX_LENGTH} tokens were analyzed"
    return scores, info


with gr.Blocks(title="Real-time AI Text Detector") as demo:
    gr.Markdown("# Real-time AI Text Detector\nType or paste English text. "
                "The prediction and its confidence update as you type.")
    box = gr.Textbox(label="Your text", lines=10, placeholder="Start typing...")
    result = gr.Label(label="Prediction (confidence)")
    status = gr.Markdown()
    # always_last: while the model is busy, only the newest text is queued
    box.change(predict, box, [result, status],
               trigger_mode="always_last", show_progress="hidden")

if __name__ == "__main__":
    demo.launch()
