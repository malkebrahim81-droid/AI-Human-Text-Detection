# Gradio Frontend — AI-Generated vs Human Text Detection

## What this delivers
A small Gradio web interface for the team's NLP binary classifier. The user pastes text, chooses an available trained model, and receives:
- Predicted class: Human or AI-generated
- Confidence scores for both classes

The implementation follows the team's notebooks: `Human = 0`, `AI = 1`; BERT uses `bert-base-uncased` and truncates input to 256 tokens; the baseline uses the saved TF-IDF vectorizer and Logistic Regression classifier.

## Required model files
The notebooks do not embed the trained weights in this frontend. Copy the saved artifacts into this folder:

```text
gradio_frontend_submission/
├── app.py
├── requirements.txt
└── models/
    ├── bert/                         # full folder saved by bert_base.ipynb
    │   ├── config.json
    │   ├── model.safetensors (or pytorch_model.bin)
    │   └── tokenizer files...
    ├── baseline_model.pkl            # from baseline_results
    └── tfidf_vectorizer.pkl          # from baseline_results
```

At least one trained model must be present. The dropdown automatically lists the models it detects.

## Setup and run (Windows)
Open CMD/PowerShell in this folder:

```bash
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open the local address printed in the terminal (normally `http://127.0.0.1:7860`).

## Setup and run (Google Colab)
Upload `app.py`, install requirements, and make sure the `models/` folder is available in the Colab working directory:

```python
!pip install -r requirements.txt
!python app.py
```

For a normal team demonstration, running locally on a laptop is recommended.

## Test checklist
1. Start the app and confirm the page opens.
2. Paste a non-empty English paragraph and click **Analyze text**.
3. Confirm that the result shows Human or AI-generated and two confidence values.
4. Switch to the other model (if both are installed) and repeat.
5. Try an empty input and confirm that a clear validation message appears.

## Design and implementation notes
- Gradio Blocks layout with a text input, model selector, Analyze button, predicted label, and confidence display.
- Models are loaded lazily and cached in memory, rather than reloaded on every prediction.
- Input is validated; empty text returns a clear Gradio error.
- The app runs locally with `share=False` and binds to `127.0.0.1`.
- No test-set data is used by the frontend; inference only.

## Integration with the team's FastAPI member
This submission loads the saved model artifacts directly. It is independent of FastAPI, which is allowed by the project brief (the small front end may call the API **or load the model directly**). If the team later chooses API integration, the request/response schema must first be agreed with the FastAPI member; it is not assumed here.

## Important limitation
A confidence score is the model's estimated class probability, not proof of who wrote the text. The classifier can make mistakes and should be presented as a project demonstration, not a definitive authorship-verification tool.
