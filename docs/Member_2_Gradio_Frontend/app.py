"""
Gradio Frontend — AI-Generated vs Human Text Detection
Loads the team's fine-tuned BERT model or TF-IDF + Logistic Regression baseline.
Expected local model folders:
  models/bert/                  (saved by bert_base.ipynb)
  models/baseline_model.pkl
  models/tfidf_vectorizer.pkl   (saved by baseline.ipynb)
Run: python app.py
"""
from pathlib import Path
import os
import gradio as gr

ROOT = Path(__file__).resolve().parent
BERT_DIR = Path(os.getenv("BERT_MODEL_DIR", ROOT / "models" / "bert"))
BASELINE_MODEL = Path(os.getenv("BASELINE_MODEL_PATH", ROOT / "models" / "baseline_model.pkl"))
VECTORIZER = Path(os.getenv("VECTORIZER_PATH", ROOT / "models" / "tfidf_vectorizer.pkl"))

_bert_tokenizer = None
_bert_model = None
_baseline_model = None
_vectorizer = None

def available_models():
    choices = []
    if BERT_DIR.exists() and (BERT_DIR / "config.json").exists():
        choices.append("BERT (bert-base-uncased)")
    if BASELINE_MODEL.exists() and VECTORIZER.exists():
        choices.append("Baseline (TF-IDF + Logistic Regression)")
    return choices

def load_bert():
    global _bert_tokenizer, _bert_model
    if _bert_model is None:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        import torch
        _bert_tokenizer = AutoTokenizer.from_pretrained(str(BERT_DIR))
        _bert_model = AutoModelForSequenceClassification.from_pretrained(str(BERT_DIR))
        _bert_model.eval()
    return _bert_tokenizer, _bert_model

def load_baseline():
    global _baseline_model, _vectorizer
    if _baseline_model is None or _vectorizer is None:
        import joblib
        _baseline_model = joblib.load(BASELINE_MODEL)
        _vectorizer = joblib.load(VECTORIZER)
    return _baseline_model, _vectorizer

def predict_text(text, selected_model):
    if not isinstance(text, str) or not text.strip():
        raise gr.Error("Please enter a non-empty text before clicking Analyze.")
    text = text.strip()

    if selected_model == "BERT (bert-base-uncased)":
        if not BERT_DIR.exists():
            raise gr.Error("BERT model folder was not found. Copy the saved models/bert folder into this project.")
        tokenizer, model = load_bert()
        import torch
        encoded = tokenizer(text, truncation=True, max_length=256, return_tensors="pt")
        with torch.inference_mode():
            logits = model(**encoded).logits
            probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
        # Notebook mapping: Human = 0, AI = 1
        confidence = {"Human": float(probs[0]), "AI-generated": float(probs[1])}

    elif selected_model == "Baseline (TF-IDF + Logistic Regression)":
        if not BASELINE_MODEL.exists() or not VECTORIZER.exists():
            raise gr.Error("Baseline files were not found. Copy baseline_model.pkl and tfidf_vectorizer.pkl into models/.")
        model, vectorizer = load_baseline()
        matrix = vectorizer.transform([text])
        probs = model.predict_proba(matrix)[0]
        # Notebook mapping: Human = 0, AI = 1
        confidence = {"Human": float(probs[0]), "AI-generated": float(probs[1])}
    else:
        raise gr.Error("No trained model is available. Add the saved BERT or baseline files first.")

    label = max(confidence, key=confidence.get)
    score = confidence[label]
    return label, confidence, f"Prediction: {label}  |  Confidence: {score:.2%}"

def build_demo():
    models = available_models()
    default = models[0] if models else "BERT (bert-base-uncased)"
    with gr.Blocks(title="Human vs AI Text Detector", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # Human vs AI Text Detector
            **NLP Classification Demo** · Enter an English text sample and let the trained model classify it.
            """
        )
        with gr.Row():
            with gr.Column(scale=3):
                input_text = gr.Textbox(
                    label="Input text",
                    placeholder="Paste the text you want to analyze here...",
                    lines=9,
                    max_lines=16
                )
                model_choice = gr.Dropdown(
                    choices=models if models else ["BERT (bert-base-uncased)", "Baseline (TF-IDF + Logistic Regression)"],
                    value=default,
                    label="Select model"
                )
                with gr.Row():
                    analyze = gr.Button("Analyze text", variant="primary")
                    clear = gr.ClearButton([input_text])
            with gr.Column(scale=2):
                prediction = gr.Textbox(label="Predicted class", interactive=False)
                confidence = gr.Label(label="Confidence scores", num_top_classes=2)
                status = gr.Markdown("Select a model and enter text to begin.")
        gr.Markdown(
            """
            ---
            **Important:** This is an educational classifier, not a guaranteed authorship detector.
            Its output is a model prediction and may be incorrect, especially for short, edited, or mixed-origin text.
            """
        )
        analyze.click(
            fn=predict_text,
            inputs=[input_text, model_choice],
            outputs=[prediction, confidence, status]
        )
        clear.click(lambda: ("", {}, "Select a model and enter text to begin."),
                    outputs=[prediction, confidence, status])
    return demo

if __name__ == "__main__":
    demo = build_demo()
    demo.launch(server_name="127.0.0.1", server_port=int(os.getenv("PORT", "7860")), share=False)
