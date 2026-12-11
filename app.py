import json
import re
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
from groq import Groq
from pypdf import PdfReader

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="StudySpark AI — PDF & Notes Quizzer",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Custom Colorful CSS
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Main background subtle gradient */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%);
        color: #f8fafc;
    }

    /* Hero Banner */
    .hero-card {
        background: linear-gradient(120deg, #6366f1 0%, #ec4899 50%, #f59e0b 100%);
        padding: 2rem 2.2rem;
        border-radius: 20px;
        box-shadow: 0 12px 32px rgba(236, 72, 153, 0.28);
        margin-bottom: 1.5rem;
        color: #ffffff;
    }
    .hero-card h1 {
        margin: 0;
        font-size: 2.3rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        color: #ffffff;
    }
    .hero-card p {
        margin: 0.5rem 0 0 0;
        font-size: 1.05rem;
        opacity: 0.95;
        color: #ffffff;
    }

    /* Glassmorphic Info Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1rem;
        backdrop-filter: blur(10px);
    }

    /* Quiz Question Card */
    .quiz-card {
        background: linear-gradient(145deg, rgba(99, 102, 241, 0.14), rgba(236, 72, 153, 0.10));
        border: 1px solid rgba(167, 139, 250, 0.35);
        border-radius: 16px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.1rem;
    }
    .quiz-q-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #fde68a;
        margin-bottom: 0.4rem;
    }

    /* Colorful Primary Buttons */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #6366f1 0%, #ec4899 100%);
        color: #ffffff;
        border: none;
        border-radius: 12px;
        font-weight: 700;
        padding: 0.6rem 1.2rem;
        box-shadow: 0 6px 18px rgba(236, 72, 153, 0.35);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 24px rgba(236, 72, 153, 0.5);
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(255, 255, 255, 0.06);
        border-radius: 12px;
        padding: 10px 20px;
        color: #e2e8f0;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #6366f1 0%, #ec4899 100%) !important;
        color: #ffffff !important;
    }

    /* Score Banner */
    .score-banner {
        background: linear-gradient(120deg, #10b981 0%, #06b6d4 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 16px;
        color: #ffffff;
        font-size: 1.25rem;
        font-weight: 800;
        text-align: center;
        margin: 1rem 0;
        box-shadow: 0 8px 24px rgba(16, 185, 129, 0.3);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------
DEFAULT_GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]

EXCLUDED_MODEL_KEYWORDS = ("whisper", "orpheus", "guard", "safeguard")


def get_groq_api_key() -> Tuple[Optional[str], bool]:
    """Load GROQ_API_KEY from Streamlit secrets if configured."""
    try:
        key = st.secrets.get("GROQ_API_KEY")
        if key and str(key).strip():
            return str(key).strip(), True
    except Exception:
        pass
    return None, False


@st.cache_data(ttl=300, show_spinner=False)
def fetch_available_groq_models(api_key: str) -> List[str]:
    """Fetch active chat models available to the user's Groq API key."""
    if not api_key:
        return DEFAULT_GROQ_MODELS
    try:
        client = Groq(api_key=api_key)
        response = client.models.list()
        models = [
            m.id
            for m in getattr(response, "data", [])
            if getattr(m, "id", None)
            and not any(kw in m.id.lower() for kw in EXCLUDED_MODEL_KEYWORDS)
        ]
        if not models:
            return DEFAULT_GROQ_MODELS

        # Put recommended models first if present
        preferred = [m for m in DEFAULT_GROQ_MODELS if m in models]
        others = sorted([m for m in models if m not in preferred])
        return preferred + others
    except Exception:
        return DEFAULT_GROQ_MODELS


def extract_text_from_pdf(uploaded_file) -> str:
    """Extract text from all pages of an uploaded PDF file."""
    reader = PdfReader(uploaded_file)
    pages_text = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages_text.append(text.strip())
    return "\n\n".join(pages_text).strip()


def trim_content(text: str, max_chars: int = 18000) -> str:
    """Keep input text within safe token limits for fast Groq responses."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    return cleaned[:max_chars]


def parse_json_safely(raw_text: str) -> Dict[str, Any]:
    """Extract and parse JSON even if wrapped in markdown code fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned)


def generate_summary(api_key: str, model: str, study_text: str) -> str:
    """Generate a structured study guide from notes."""
    client = Groq(api_key=api_key)
    prompt = (
        "Turn the following study material into a clear, engaging study guide.\n"
        "Format using Markdown with:\n"
        "1. **Overview** (2-3 sentences)\n"
        "2. **Key Concepts & Definitions** (bullet points with bold terms)\n"
        "3. **Important Formulas / Facts to Remember** (if applicable)\n"
        "4. **Quick Revision Takeaways** (3-5 crisp bullets)\n\n"
        f"STUDY MATERIAL:\n{trim_content(study_text)}"
    )
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are an enthusiastic, clear tutor who simplifies complex topics.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.4,
        max_tokens=1500,
    )
    return completion.choices[0].message.content


def generate_quiz(
    api_key: str, model: str, study_text: str, num_questions: int, difficulty: str
) -> List[Dict[str, Any]]:
    """Generate a structured multiple-choice quiz in JSON format using Groq."""
    client = Groq(api_key=api_key)
    prompt = (
        f"Create a {difficulty}-level multiple-choice quiz with exactly {num_questions} questions "
        "based strictly on the study material below.\n"
        "Return ONLY valid JSON with no extra text, using this exact structure:\n"
        "{\n"
        '  "questions": [\n'
        "    {\n"
        '      "question": "Question text here?",\n'
        '      "options": ["Option A", "Option B", "Option C", "Option D"],\n'
        '      "answer_index": 0,\n'
        '      "explanation": "Short explanation of why this option is correct."\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        f"STUDY MATERIAL:\n{trim_content(study_text)}"
    )

    messages = [
        {
            "role": "system",
            "content": "You are an expert exam question writer. Always output valid JSON only.",
        },
        {"role": "user", "content": prompt},
    ]

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0.5,
            max_tokens=2048,
        )
    except Exception:
        # Fallback if a selected model doesn't support response_format
        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.5,
            max_tokens=2048,
        )

    raw = completion.choices[0].message.content or ""
    data = parse_json_safely(raw)
    questions = data.get("questions", [])
    if not isinstance(questions, list) or not questions:
        raise ValueError("Groq returned an empty quiz. Please try again.")
    return questions


def answer_doubt(api_key: str, model: str, study_text: str, question: str) -> str:
    """Answer a specific student question based on the uploaded material."""
    client = Groq(api_key=api_key)
    prompt = (
        f"Student Question: {question}\n\n"
        "Explain the answer clearly in plain English with a simple example if helpful, "
        "using the study material below as your primary reference.\n\n"
        f"STUDY MATERIAL:\n{trim_content(study_text)}"
    )
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are a friendly, patient tutor who explains concepts simply.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.4,
        max_tokens=1024,
    )
    return completion.choices[0].message.content


# -----------------------------------------------------------------------------
# Session State
# -----------------------------------------------------------------------------
if "study_text" not in st.session_state:
    st.session_state.study_text = ""
if "summary_md" not in st.session_state:
    st.session_state.summary_md = None
if "quiz_questions" not in st.session_state:
    st.session_state.quiz_questions = None
if "quiz_submitted" not in st.session_state:
    st.session_state.quiz_submitted = False
if "doubt_answer" not in st.session_state:
    st.session_state.doubt_answer = None

# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎨 StudySpark Settings")

    secret_key, has_secret = get_groq_api_key()
    if has_secret:
        st.success("Groq API key loaded from Secrets.")
        override = st.text_input(
            "Override Groq API Key (optional)",
            type="password",
            placeholder="gsk_...",
        )
        groq_api_key = override.strip() if override.strip() else secret_key
    else:
        groq_api_key = st.text_input(
            "Groq API Key",
            type="password",
            placeholder="gsk_...",
            help="Get a free key at console.groq.com",
        ).strip()
        if not groq_api_key:
            st.info("Enter your Groq API key here or add `GROQ_API_KEY` in Streamlit Secrets.")

    available_models = fetch_available_groq_models(groq_api_key or "")
    groq_model = st.selectbox(
        "Groq Model",
        options=available_models,
        index=0,
        help="Automatically populated with active models on your Groq account.",
    )

    st.divider()
    st.markdown("### 📝 Quiz Preferences")
    num_questions = st.slider("Number of Questions", min_value=3, max_value=15, value=5)
    difficulty = st.select_slider(
        "Difficulty Level",
        options=["Easy", "Medium", "Hard"],
        value="Medium",
    )

# -----------------------------------------------------------------------------
# Hero Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <h1>✨ StudySpark AI — PDF & Notes Quizzer</h1>
        <p>Upload any PDF chapter or paste your study notes to generate vibrant study guides, interactive MCQ quizzes, and instant explanations powered by Groq.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Input Section
# -----------------------------------------------------------------------------
input_col1, input_col2 = st.columns([1, 1.3], gap="large")

with input_col1:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("📄 Upload a PDF")
    uploaded_pdf = st.file_uploader("Choose a PDF file", type=["pdf"])
    if uploaded_pdf is not None:
        with st.spinner("Reading PDF..."):
            try:
                extracted = extract_text_from_pdf(uploaded_pdf)
                if extracted:
                    st.session_state.study_text = extracted
                    st.success(f"Loaded PDF ({len(extracted):,} characters extracted).")
                else:
                    st.warning("Could not extract text from this PDF (it may be a scanned image).")
            except Exception as e:
                st.error(f"Failed to read PDF: {e}")
    st.markdown("</div>", unsafe_allow_html=True)

with input_col2:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("✍️ Or Paste Your Notes")
    pasted_notes = st.text_area(
        "Paste lecture notes, textbook text, or a topic summary",
        height=140,
        placeholder="Paste your notes here...",
    )
    if pasted_notes.strip():
        st.session_state.study_text = pasted_notes.strip()
    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Workspace Tabs
# -----------------------------------------------------------------------------
if st.session_state.study_text:
    tab1, tab2, tab3 = st.tabs(
        ["📚 Study Guide", "🎯 Interactive Quiz", "💡 Ask a Doubt"]
    )

    # --- TAB 1: STUDY GUIDE ---
    with tab1:
        st.subheader("Smart Summary & Key Concepts")
        if st.button("✨ Generate Study Guide", type="primary"):
            if not groq_api_key:
                st.warning("Please enter your Groq API key in the sidebar.")
            else:
                with st.spinner("Crafting your study guide..."):
                    try:
                        st.session_state.summary_md = generate_summary(
                            groq_api_key, groq_model, st.session_state.study_text
                        )
                    except Exception as e:
                        st.error(f"Groq API error: {e}")

        if st.session_state.summary_md:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown(st.session_state.summary_md)
            st.markdown("</div>", unsafe_allow_html=True)

    # --- TAB 2: INTERACTIVE QUIZ ---
    with tab2:
        st.subheader(f"Interactive MCQ Quiz ({difficulty} • {num_questions} Questions)")
        if st.button("🚀 Generate New Quiz", type="primary"):
            if not groq_api_key:
                st.warning("Please enter your Groq API key in the sidebar.")
            else:
                with st.spinner("Building your custom quiz..."):
                    try:
                        st.session_state.quiz_questions = generate_quiz(
                            groq_api_key,
                            groq_model,
                            st.session_state.study_text,
                            num_questions,
                            difficulty,
                        )
                        st.session_state.quiz_submitted = False
                    except Exception as e:
                        st.error(f"Could not generate quiz: {e}")

        if st.session_state.quiz_questions:
            questions = st.session_state.quiz_questions
            with st.form("quiz_form"):
                for idx, q in enumerate(questions):
                    st.markdown(
                        f'<div class="quiz-card"><div class="quiz-q-title">Q{idx + 1}. {q["question"]}</div></div>',
                        unsafe_allow_html=True,
                    )
                    st.radio(
                        f"Select answer for Q{idx + 1}",
                        options=q["options"],
                        index=None,
                        key=f"quiz_q_{idx}",
                        label_visibility="collapsed",
                    )

                submitted = st.form_submit_button("✅ Submit & Grade Quiz", type="primary")
                if submitted:
                    st.session_state.quiz_submitted = True

            if st.session_state.quiz_submitted:
                score = 0
                for idx, q in enumerate(questions):
                    chosen = st.session_state.get(f"quiz_q_{idx}")
                    correct_idx = int(q.get("answer_index", 0))
                    correct_opt = (
                        q["options"][correct_idx]
                        if 0 <= correct_idx < len(q["options"])
                        else q["options"][0]
                    )

                    if chosen == correct_opt:
                        score += 1
                        st.success(f"**Q{idx + 1}: Correct!** — {q.get('explanation', '')}")
                    else:
                        st.error(
                            f"**Q{idx + 1}: Incorrect.** You chose: `{chosen or 'No answer'}` | "
                            f"Correct answer: **{correct_opt}** — {q.get('explanation', '')}"
                        )

                pct = int((score / len(questions)) * 100)
                st.markdown(
                    f'<div class="score-banner">🏆 Final Score: {score} / {len(questions)} ({pct}%)</div>',
                    unsafe_allow_html=True,
                )
                if pct >= 80:
                    st.balloons()

    # --- TAB 3: ASK A DOUBT ---
    with tab3:
        st.subheader("Explain Simply / Ask a Doubt")
        doubt_q = st.text_input(
            "What part of these notes is confusing?",
            placeholder="e.g., Explain the main formula in simple terms with an example",
        )
        if st.button("💬 Ask Groq Tutor", type="primary"):
            if not groq_api_key:
                st.warning("Please enter your Groq API key in the sidebar.")
            elif not doubt_q.strip():
                st.warning("Please type a question first.")
            else:
                with st.spinner("Thinking..."):
                    try:
                        st.session_state.doubt_answer = answer_doubt(
                            groq_api_key, groq_model, st.session_state.study_text, doubt_q.strip()
                        )
                    except Exception as e:
                        st.error(f"Groq API error: {e}")

        if st.session_state.doubt_answer:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown(st.session_state.doubt_answer)
            st.markdown("</div>", unsafe_allow_html=True)
else:
    st.info("👆 Upload a PDF or paste some study notes above to unlock the Study Guide, Quizzer, and AI Tutor.")
