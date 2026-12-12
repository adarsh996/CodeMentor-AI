"""
CodeMentor AI — API-powered Python debugging and Socratic learning.
Gemini performs general-purpose code analysis; the local ML model is an
additional signal, not the source of truth.
"""
import os
import re
import ast
import json
import textwrap
from pathlib import Path
from difflib import SequenceMatcher

import joblib
import pandas as pd
import streamlit as st
from google import genai
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
DATA_PATH = ROOT / "data.xlsx"
MODEL_PATH = ROOT / "bug_classifier.joblib"
METRICS_PATH = ROOT / "model_metrics.json"

st.set_page_config(page_title="CodeMentor AI", page_icon="💻", layout="wide")

# ---------------- THEME ----------------
st.sidebar.title("Appearance")
if "theme_select" not in st.session_state:
    st.session_state.theme_select = "Dark"
theme = st.sidebar.selectbox("Choose Website Theme", ["Dark", "Light"], key="theme_select")
if theme == "Dark":
    bg, card, fg, editor = "#0E1117", "#1B2230", "#F5F7FA", "#111827"
else:
    bg, card, fg, editor = "#F4F7FB", "#FFFFFF", "#172033", "#EDF2F7"

st.markdown(f"""
<style>
.stApp {{background-color:{bg}; color:{fg};}}
section[data-testid="stSidebar"] {{background-color:{card};}}
h1,h2,h3,h4,p,label,.stMarkdown,[data-testid="stWidgetLabel"] {{color:{fg} !important;}}
.stTextArea textarea,.stTextInput input {{
 background-color:{editor}!important;color:{fg}!important;
 -webkit-text-fill-color:{fg}!important;border:1px solid #64748b!important;
 caret-color:{fg}!important;font-family:Consolas,monospace!important;
}}
.stButton button {{background:#2563EB!important;color:white!important;border:0!important;
 border-radius:9px;font-weight:600;}}
.stButton button:hover {{background:#1D4ED8!important;color:white!important;}}
.stSelectbox div[data-baseweb="select"] {{background:{editor};}}
.stSelectbox div[data-baseweb="select"] * {{color:{fg};}}
div[data-testid="stAlert"]>div {{background:{card}!important;}}
div[data-testid="stAlert"] p,div[data-testid="stAlert"] span,
div[data-testid="stAlert"] [data-testid="stMarkdownContainer"] {{color:{fg}!important;}}
</style>
""", unsafe_allow_html=True)


# ---------------- DATA + LOCAL ML ----------------
def clean_code(code):
    code = re.sub(r"(?m)^\s*# Sample ID: \d+\s*$", "", str(code))
    return textwrap.dedent(code).strip()


@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        return pd.DataFrame(columns=["buggy_clean", "fixed_clean"])
    data = pd.read_excel(DATA_PATH)
    if not {"buggy_code", "fixed_code"}.issubset(data.columns):
        return pd.DataFrame(columns=["buggy_clean", "fixed_clean"])
    data["buggy_clean"] = data["buggy_code"].map(clean_code)
    data["fixed_clean"] = data["fixed_code"].map(clean_code)
    return data.drop_duplicates("buggy_clean", keep="first").reset_index(drop=True)


@st.cache_resource
def load_classifier():
    if not MODEL_PATH.exists():
        return None
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        return None


@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        try:
            return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


df = load_dataset()
classifier = load_classifier()
metrics = load_metrics()


# ---------------- GEMINI API ----------------
def get_saved_gemini_key():
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        try:
            key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        except Exception:
            key = ""
    return key


st.sidebar.title("🔐 AI Configuration")
saved_key = get_saved_gemini_key()
api_key = st.sidebar.text_input(
    "Gemini API key", value=saved_key, type="password",
    help="Paste your Google AI Studio key. It is used for this app session only."
).strip()
model_name = st.sidebar.text_input(
    "Gemini model", value=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    help="Use a model available to your Google AI Studio API key."
).strip() or "gemini-3.5-flash-lite"

client = None
if api_key:
    try:
        client = genai.Client(api_key=api_key)
        st.sidebar.success("Gemini key entered")
    except Exception as exc:
        st.sidebar.error(f"Gemini initialization failed: {exc}")
else:
    st.sidebar.info("Add a Gemini key to enable general-purpose AI analysis and mentoring.")


def call_gemini(prompt, json_mode=False):
    """Call the selected Gemini model, with one configurable fallback model."""
    if client is None:
        raise RuntimeError("Gemini API key is missing. Add it in the sidebar.")
    config = {"temperature": 0.25}
    if json_mode:
        config["response_mime_type"] = "application/json"

    candidates = [model_name]
    fallback_model = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite").strip()
    if fallback_model and fallback_model not in candidates:
        candidates.append(fallback_model)

    last_error = None
    for candidate in candidates:
        try:
            response = client.models.generate_content(
                model=candidate, contents=prompt, config=config
            )
            result = getattr(response, "text", None)
            if not result:
                raise RuntimeError(f"Gemini model {candidate} returned an empty response.")
            return result.strip()
        except Exception as exc:
            last_error = exc
            message = str(exc).lower()
            # Retry with fallback only for unavailable/unknown model errors.
            if candidate != candidates[0] or not any(
                token in message for token in ("404", "not_found", "not found", "no longer available", "unsupported model")
            ):
                raise
    raise RuntimeError(f"Gemini request failed for configured models: {last_error}")


def parse_json_response(raw):
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, flags=re.S)
        if match:
            return json.loads(match.group(0))
        raise ValueError("The AI response was not valid JSON.")


# ---------------- STATIC CHECKS + CLASSIFICATION ----------------
def check_syntax(code):
    try:
        ast.parse(code)
        return {"status": "No syntax error detected", "error": None, "line": None, "column": None}
    except IndentationError as exc:
        return {"status": "Indentation error detected", "error": exc.msg,
                "line": exc.lineno, "column": exc.offset}
    except SyntaxError as exc:
        return {"status": "Syntax error detected", "error": exc.msg,
                "line": exc.lineno, "column": exc.offset}


def model_input(code):
    syntax = check_syntax(code)
    tag = "AST_VALID" if syntax["error"] is None else f"AST_ERROR {syntax['error']}"
    return f"{tag}\n{code}"


def local_classification(code, syntax_result):
    prediction = None
    if classifier is not None:
        try:
            prediction = str(classifier.predict([model_input(code)])[0])
        except Exception:
            pass
    if syntax_result["error"]:
        category = "Indentation Error" if syntax_result["status"].startswith("Indentation") else "Syntax Error"
    else:
        category = prediction or "Needs semantic analysis"
    return {
        "category": category,
        "ml_prediction": prediction or "No local ML prediction",
        "source": "Python AST + local ML (supporting signal)"
    }


def find_dataset_example(code):
    if df.empty:
        return None
    best_row, best_score = None, 0.0
    cleaned = clean_code(code)
    for _, row in df.iterrows():
        score = SequenceMatcher(None, cleaned, row["buggy_clean"]).ratio()
        if score > best_score:
            best_row, best_score = row, score
    if best_row is not None and best_score >= 0.88:
        return {"similarity": round(best_score, 3), "fixed_code": best_row["fixed_clean"]}
    return None


# ---------------- GENERAL-PURPOSE AI DEBUGGING ----------------
def fallback_analysis(code, syntax_result, local_result):
    issues = []
    if syntax_result["error"]:
        issues.append({
            "category": local_result["category"], "severity": "High",
            "line": syntax_result["line"], "problem": syntax_result["error"],
            "why_it_matters": "Python cannot parse this statement as written.",
            "suggestion": "Inspect the indicated line and the surrounding syntax."
        })
    else:
        issues.append({
            "category": "Needs deeper analysis", "severity": "Unknown",
            "line": None, "problem": "Static syntax checks passed; runtime and logic correctness are not verified.",
            "why_it_matters": "Valid syntax does not guarantee correct output.",
            "suggestion": "Run representative tests and check expected versus actual behavior."
        })
    return {
        "summary": "Local checks completed. Add a Gemini API key for AI review of runtime, logic, design and edge cases.",
        "primary_category": local_result["category"],
        "confidence": "Limited",
        "issues": issues,
        "tests_to_try": ["Test a normal input", "Test an empty or boundary input", "Compare actual output with expected output"],
        "overall_advice": "No program execution has been performed by this page."
    }


def analyze_code_with_ai(code, syntax_result, local_result, dataset_example):
    prompt = f"""
You are a senior Python debugging engineer and code reviewer. Analyze arbitrary Python code,
not just examples from a training dataset. Inspect syntax, runtime risks, logic, data handling,
algorithms, APIs, security, performance and edge cases where relevant.
Do not assume there is a bug if the code is correct. Do not invent line numbers.
Return ONLY valid JSON with this exact shape:
{{
 "summary": "short overall assessment",
 "primary_category": "one precise category, e.g. Syntax, NameError, TypeError, Logic, Algorithm, Data handling, API/Network, Security, Performance, No clear defect",
 "confidence": "High, Medium, or Low",
 "issues": [
  {{
   "category": "specific defect category",
   "severity": "Critical, High, Medium, Low, or Info",
   "line": 1,
   "problem": "what is actually wrong; use null if no reliable line",
   "why_it_matters": "specific consequence",
   "suggestion": "problem-specific direction to fix it, not generic boilerplate"
  }}
 ],
 "tests_to_try": ["specific test case 1", "specific test case 2"],
 "overall_advice": "short next step"
}}
If there are no identifiable defects, return an empty issues array and explain what has and has not been verified.
Separate confirmed syntax errors from likely runtime or logic risks. The code is not executed by you.
Avoid returning a complete rewritten program. The user is learning.
PYTHON CODE:
```python
{code}
```
PYTHON AST CHECK: {json.dumps(syntax_result)}
LOCAL ML SUPPORTING PREDICTION: {json.dumps(local_result)}
OPTIONAL DATASET NEAREST EXAMPLE (not authoritative): {json.dumps(dataset_example)}
"""
    raw = call_gemini(prompt, json_mode=True)
    result = parse_json_response(raw)
    if not isinstance(result, dict) or not isinstance(result.get("issues", []), list):
        raise ValueError("Gemini returned an unexpected analysis structure.")
    result.setdefault("summary", "AI analysis completed.")
    result.setdefault("primary_category", "Unclassified")
    result.setdefault("confidence", "Unspecified")
    result.setdefault("tests_to_try", [])
    result.setdefault("overall_advice", "Review the findings and test your changes.")
    return result


# ---------------- PROBLEM-SPECIFIC SOCRATIC HINTS ----------------
HINT_STYLES = [
    "Concept hint: explain the Python concept involved without stating the fix.",
    "Code-location hint: direct attention to the relevant expression or line and explain what to inspect.",
    "Diagnostic question: ask a targeted question that helps the student reason about the cause.",
    "Trace hint: ask the student to trace variable values or execution step by step.",
    "Test-case hint: suggest a tiny input or test that exposes the defect, without giving the answer.",
    "Edge-case hint: help the student consider a boundary condition or hidden assumption."
]


def generate_hint(code, analysis, hint_history, hint_number):
    style = HINT_STYLES[(hint_number - 1) % len(HINT_STYLES)]
    prompt = f"""
You are a supportive Socratic Python tutor. Give exactly ONE new, useful hint for this student's
specific code. {style}
The hint must be based on the identified issue(s), not a generic template. Adapt language to a beginner.
Do not give corrected code or directly reveal the final fix. Do not repeat earlier hints.
If no defect is established, make the hint a code-understanding or testing prompt, not a fabricated bug.
Return:
Hint {hint_number} — [short hint type]
[2-4 clear sentences]
Then one short guiding question.
CODE:
```python
{code}
```
AI DEBUG ANALYSIS:
{json.dumps(analysis, ensure_ascii=False)}
PREVIOUS HINTS:
{json.dumps(hint_history, ensure_ascii=False)}
"""
    return call_gemini(prompt)


def mentor_reply(code, analysis, conversation, question):
    prompt = f"""
You are CodeMentor AI, a friendly Socratic Python mentor. Help the learner debug any Python topic.
Use their exact code and the analysis below. Tailor explanations to this problem and their latest message.
Explain concepts simply, ask one focused guiding question, and offer a small next step.
Do not automatically reveal a full corrected program unless they explicitly ask for the solution.
Never claim you executed the code. Distinguish confirmed errors from hypotheses.
CODE:
```python
{code}
```
AI ANALYSIS:
{json.dumps(analysis, ensure_ascii=False)}
CONVERSATION:
{conversation}
LATEST STUDENT MESSAGE:
{question}
"""
    return call_gemini(prompt)


def evaluate_attempt(original_code, attempt_code, analysis):
    prompt = f"""
Act as a Python code reviewer and tutor. Compare the student's attempted fix with the original code
and the identified issues. Do not claim code was executed. Return JSON:
{{
 "verdict": "Improved, Partially improved, Needs work, or Cannot determine",
 "resolved": ["issues that appear addressed"],
 "remaining": ["issues still visible or not addressed"],
 "feedback": "specific encouraging feedback",
 "next_step": "one actionable next step"
}}
Original code:
```python
{original_code}
```
Student attempt:
```python
{attempt_code}
```
AI analysis:
{json.dumps(analysis, ensure_ascii=False)}
"""
    return parse_json_response(call_gemini(prompt, json_mode=True))


# ---------------- HEADER ----------------
st.title("💻 CodeMentor AI")
st.subheader("AI-powered Python debugging, classification and learning")
st.write("Analyze code beyond the examples in a training spreadsheet. Gemini reviews each submitted problem; local AST and ML checks provide supporting signals.")
st.divider()

st.sidebar.title("💻 CodeMentor AI")
st.sidebar.write("General-purpose Gemini analysis + local Python checks")
st.sidebar.metric("Dataset examples", len(df))
st.sidebar.metric("Distinct dataset patterns", int(df["buggy_clean"].nunique()) if not df.empty else 0)
st.sidebar.metric("Local ML", "Ready" if classifier is not None else "Unavailable")
st.sidebar.caption("The dataset is now optional context, not a limit on the problems AI can analyze.")


# ---------------- EDITOR ----------------
st.header("📝 Python Code Editor")
DEFAULT_CODE = """def average(numbers):
    return sum(numbers) / len(numbers)

print(average([10, 20, 30]))
"""

def clear_app():
    for key in (
        "student_code", "analysis", "chat_history", "student_attempt_code",
        "hint_history", "attempt_feedback", "last_hint_error"
    ):
        st.session_state.pop(key, None)

if "student_code" not in st.session_state:
    st.session_state.student_code = DEFAULT_CODE

student_code = st.text_area("Write or paste your Python code:", height=260, key="student_code")
left, right = st.columns(2)
with left:
    debug_button = st.button("🔍 Analyze & Debug Code", use_container_width=True, type="primary")
with right:
    st.button("🗑️ Clear / New Problem", use_container_width=True, on_click=clear_app)

if debug_button:
    if not student_code.strip():
        st.warning("Please enter Python code first.")
    else:
        syntax_result = check_syntax(student_code)
        local_result = local_classification(student_code, syntax_result)
        dataset_example = find_dataset_example(student_code)
        with st.spinner("Analyzing syntax, possible runtime issues, logic and edge cases..."):
            if client is not None:
                try:
                    ai_analysis = analyze_code_with_ai(student_code, syntax_result, local_result, dataset_example)
                    analysis_source = "Gemini AI + Python AST + local ML"
                    ai_error = None
                except Exception as exc:
                    ai_analysis = fallback_analysis(student_code, syntax_result, local_result)
                    analysis_source = "Local fallback (Gemini request failed)"
                    ai_error = str(exc)
            else:
                ai_analysis = fallback_analysis(student_code, syntax_result, local_result)
                analysis_source = "Local checks only"
                ai_error = "Add a Gemini API key in the sidebar to enable general-purpose AI analysis."
        st.session_state.analysis = {
            "code": student_code, "syntax": syntax_result, "local": local_result,
            "ai": ai_analysis, "dataset_example": dataset_example,
            "source": analysis_source, "ai_error": ai_error
        }
        st.session_state.chat_history = []
        st.session_state.hint_history = []
        st.session_state.student_attempt_code = student_code
        st.session_state.attempt_feedback = None
        st.session_state.last_hint_error = None


# ---------------- SMART DEBUGGING RESULTS ----------------
if "analysis" in st.session_state:
    a = st.session_state.analysis
    st.divider()
    st.header("🔍 Smart Debugging Results")
    st.caption(f"Analysis source: {a['source']}")

    if a.get("ai_error"):
        st.warning(a["ai_error"])

    if a["syntax"]["error"]:
        st.error(f"{a['syntax']['status']}: {a['syntax']['error']}")
        st.write(f"**Line:** {a['syntax']['line']}  |  **Column:** {a['syntax']['column']}")
    else:
        st.success("Python AST syntax check passed. Runtime and logic still need review.")

    st.subheader("AI problem analysis")
    ai = a["ai"]
    st.write(ai.get("summary", "Analysis completed."))
    c1, c2 = st.columns(2)
    c1.metric("Primary classification", ai.get("primary_category", "Unclassified"))
    c2.metric("AI confidence", ai.get("confidence", "Unspecified"))

    issues = ai.get("issues", [])
    if issues:
        for idx, issue in enumerate(issues, start=1):
            severity = issue.get("severity", "Info")
            title_text = f"{idx}. {issue.get('category', 'Issue')} — {severity}"
            with st.expander(title_text, expanded=(idx == 1)):
                if issue.get("line") is not None:
                    st.write(f"**Line:** {issue.get('line')}")
                st.write(f"**Problem:** {issue.get('problem', 'Not specified')}")
                st.write(f"**Why it matters:** {issue.get('why_it_matters', 'Not specified')}")
                st.write(f"**Suggested direction:** {issue.get('suggestion', 'Review this section.')}")
    else:
        st.success("The AI did not identify a definite defect in the submitted code.")
        st.write("This is not proof that the program is correct; use the suggested tests below.")

    st.subheader("🧠 Error classification")
    st.write(f"**AI classification:** {ai.get('primary_category', 'Unclassified')}")
    st.write(f"**Local ML supporting prediction:** {a['local']['ml_prediction']}")
    st.caption("Gemini classifies the current code using its actual context. The small dataset-trained model is only a secondary signal.")
    tests = ai.get("tests_to_try", [])
    if tests:
        st.subheader("Tests worth trying")
        for test in tests:
            st.markdown(f"- {test}")
    st.info(ai.get("overall_advice", "Review each issue and test the program."))

    if a.get("dataset_example"):
        with st.expander("Related training-data example (optional reference)"):
            st.write(f"Similarity: {a['dataset_example']['similarity'] * 100:.1f}%")
            st.code(a["dataset_example"]["fixed_code"], language="python")
    with st.expander("Local model evaluation details"):
        st.json(metrics if metrics else {"message": "No training metrics found."})


    # ---------------- INTERACTIVE SOCRATIC MENTOR ----------------
    st.divider()
    st.header("🤖 Interactive Socratic AI Mentor")
    st.write("Your original code stays visible below. Try to solve the problem yourself; the mentor gives different hints based on the actual issue.")

    st.subheader("Your code — edit your own attempt")
    st.caption("This starts with the exact code you submitted for debugging. Change it as you work through the hints.")
    st.text_area("Working code", height=230, key="student_attempt_code")

    hint_col, check_col = st.columns(2)
    with hint_col:
        next_hint = st.button("💡 Give me a problem-specific hint", use_container_width=True,
                              disabled=(client is None))
    with check_col:
        check_attempt = st.button("✅ Review my attempt", use_container_width=True,
                                  disabled=(client is None))

    if client is None:
        st.info("Enter your Gemini API key in the sidebar to enable AI-generated analysis, dynamic hints and attempt review. Local syntax checking and ML classification remain available.")

    if next_hint:
        number = len(st.session_state.get("hint_history", [])) + 1
        with st.spinner("Creating a hint for this exact problem..."):
            try:
                hint = generate_hint(a["code"], ai, st.session_state.get("hint_history", []), number)
                st.session_state.hint_history.append(hint)
                st.session_state.last_hint_error = None
            except Exception as exc:
                st.session_state.last_hint_error = str(exc)
        st.rerun()

    if st.session_state.get("last_hint_error"):
        st.error(f"Could not generate a hint: {st.session_state.last_hint_error}")

    hints = st.session_state.get("hint_history", [])
    if hints:
        st.subheader(f"Your hints ({len(hints)})")
        for i, hint in enumerate(hints, start=1):
            with st.container(border=True):
                st.markdown(hint)
    elif client is not None:
        st.caption("No hints yet. Choose the hint button when you are ready. Each hint uses a different teaching approach.")

    if check_attempt:
        with st.spinner("Reviewing your changes against the identified problems..."):
            try:
                st.session_state.attempt_feedback = evaluate_attempt(
                    a["code"], st.session_state.student_attempt_code, ai
                )
            except Exception as exc:
                st.session_state.attempt_feedback = {"error": str(exc)}
        st.rerun()

    feedback = st.session_state.get("attempt_feedback")
    if feedback:
        st.subheader("Attempt feedback")
        if feedback.get("error"):
            st.error(feedback["error"])
        else:
            st.write(f"**Result:** {feedback.get('verdict', 'Review complete')}")
            st.write(feedback.get("feedback", ""))
            if feedback.get("resolved"):
                st.write("**Issues addressed:**")
                for item in feedback["resolved"]:
                    st.markdown(f"- {item}")
            if feedback.get("remaining"):
                st.write("**Still to review:**")
                for item in feedback["remaining"]:
                    st.markdown(f"- {item}")
            st.info(feedback.get("next_step", "Keep testing your changes."))

    st.subheader("Ask the AI Mentor")
    for message in st.session_state.get("chat_history", []):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask about the error, your hint or your attempted fix...")
    if question and client is not None:
        st.session_state.chat_history.append({"role": "user", "content": question})
        conversation = "\n".join(
            f"{m['role']}: {m['content']}" for m in st.session_state.chat_history
        )
        with st.spinner("Your mentor is thinking..."):
            try:
                answer = mentor_reply(a["code"], ai, conversation, question)
            except Exception as exc:
                answer = f"Gemini API error: {exc}"
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        st.rerun()

st.divider()
st.markdown("<center>💙 CodeMentor AI | Understand the problem. Think through the fix. Learn by doing.</center>",
            unsafe_allow_html=True)
