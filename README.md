# CodeMentor AI — Streamlit + Machine Learning

This package replaces the previous Flask/React entry point with the Streamlit
application supplied for this project, enhanced with a trained Scikit-learn
Python defect classifier.

## Features

- Streamlit CodeMentor AI interface with dark/light theme.
- Python AST syntax and indentation checking.
- Scikit-learn TF-IDF + LinearSVC defect-category classifier.
- Dataset similarity matching for known buggy/fixed examples.
- Optional Gemini Socratic AI mentor and progressive hints.
- Joblib model persistence (`bug_classifier.joblib`).
- Training/evaluation script (`train_model.py`).

## Run on Windows

Open PowerShell in this folder:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The trained model is included. To retrain it from `data.xlsx`:

```powershell
python train_model.py
```

Then restart Streamlit.

## Gemini API (optional)

The local AST and ML features work without a Gemini key. To enable the AI Mentor:

**Option 1 — easiest:** Run the app, then paste your Google AI Studio API key
into the **Gemini API key** password field in the left sidebar. The key is used
only in the running Streamlit session.

**Option 2 — local .env file:** Copy `.env.example` to a file named `.env` in
this folder, then replace the placeholder with your own key:

```text
GEMINI_API_KEY=your-google-ai-studio-key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Restart the app after changing `.env`. Never share the `.env` file or commit it.
The `.gitignore` excludes `.env`. You can optionally change `GEMINI_MODEL` to
another model available to your Google AI Studio API key.

## Dataset and evaluation caveat

The workbook contains 1,000 rows but only 10 distinct buggy/fixed pairs after
removing the `# Sample ID` comments and duplicate pairs. One pair is unchanged.
The classifier's labels are weak labels derived from the observed buggy-to-fixed
code transformations, not verified human annotations. The included evaluation
uses leave-one-distinct-pair-out validation to avoid a random-row duplicate leak.
With only 10 distinct patterns, the score is unstable and the classifier should
be treated as a hackathon prototype, not a production-grade detector. It cannot
reliably discover arbitrary runtime or logical bugs from this small dataset.

AST checks confirm syntax/indentation issues. For syntactically valid code, the
ML output is a predicted category and is not proof that a defect exists. Logical
correctness still requires understanding the intended behaviour and testing.

## Project files

- `app.py` — main Streamlit application.
- `data.xlsx` — original uploaded dataset.
- `bug_classifier.joblib` — trained Scikit-learn pipeline.
- `train_model.py` — repeatable model training and evaluation.
- `model_metrics.json` — training data summary and holdout evaluation.
- `labelled_training_data.csv` — transparent weak labels used for training.
- `requirements.txt` — Python dependencies.


## Universal Gemini debugging upgrade

The spreadsheet and local Scikit-learn model are supporting references only. When a
Gemini API key is configured, Gemini analyzes the submitted code itself and can
classify problem types beyond the training examples (syntax, runtime, logic,
algorithms, data handling, APIs, security, performance and edge cases).

The Socratic Mentor now keeps the submitted code in an editable working box.
Hints are generated for the current code and analysis using different teaching
styles (concept, code location, diagnostic question, execution trace, test case,
and edge case). Attempt review checks which identified issues appear resolved.

### Configure Gemini

1. Copy `.env.example` to `.env` in this project folder.
2. Put your own key after `GEMINI_API_KEY=`.
3. Keep `.env` private; it is excluded by `.gitignore`. Or paste the key into
   the password field in the app sidebar for the current session.
4. Install packages and run:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Gemini API usage may be subject to Google's quotas and billing/availability.
The application does not execute arbitrary submitted code; AI feedback is a
static review and must be validated by running appropriate tests in a safe
environment. Never paste private credentials or production secrets into code.


### Gemini model availability

The default model is `gemini-3.5-flash-lite`. If your Google AI Studio account
does not have access to the selected model, choose a model available to your
API key in the app's **Gemini model** field. You may also set
`GEMINI_FALLBACK_MODEL` in `.env`; the app retries that fallback when the
selected model returns a model-not-found/unavailable response.
