import re
import html

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from google import genai
from sklearn.linear_model import LinearRegression


# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Elevate | AI Placement Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# PROFESSIONAL UI DESIGN
# =========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --ink: #17243a;
        --muted: #718096;
        --blue: #315efb;
        --blue-soft: #edf2ff;
        --line: #e8edf5;
        --surface: #ffffff;
        --canvas: #f5f7fb;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: var(--canvas);
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: rgba(245,247,251,0.88);
    }

    [data-testid="stSidebar"] {
        background: #111d33;
        border-right: 1px solid rgba(255,255,255,0.07);
    }

    [data-testid="stSidebar"] * {
        color: #e8eefb;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #aebbd2;
    }

    [data-testid="stSidebar"] .stRadio label {
        padding: 7px 10px;
        border-radius: 9px;
    }

    [data-testid="stSidebar"] .stRadio label:hover {
        background: rgba(255,255,255,0.08);
    }

    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        color: #aebbd2;
    }

    .brand-lockup {
        display: flex;
        align-items: center;
        gap: 11px;
        padding: 10px 4px 24px 4px;
    }

    .brand-mark {
        width: 42px;
        height: 42px;
        border-radius: 13px;
        background: linear-gradient(135deg, #5578ff, #315efb);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 21px;
        box-shadow: 0 8px 22px rgba(49,94,251,.30);
    }

    .brand-name {
        font-family: 'Manrope', sans-serif;
        color: white;
        font-size: 19px;
        font-weight: 800;
        letter-spacing: -0.5px;
        line-height: 1.1;
    }

    .brand-sub {
        color: #9aa9c2;
        font-size: 11px;
        margin-top: 4px;
        letter-spacing: .7px;
        text-transform: uppercase;
    }

    .page-eyebrow {
        color: var(--blue);
        text-transform: uppercase;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.5px;
        margin-bottom: 8px;
    }

    .page-title {
        font-family: 'Manrope', sans-serif;
        color: var(--ink);
        font-size: clamp(27px, 3vw, 36px);
        line-height: 1.18;
        font-weight: 800;
        letter-spacing: -1.2px;
        margin: 0 0 7px 0;
    }

    .page-subtitle {
        color: var(--muted);
        font-size: 14px;
        margin-bottom: 24px;
    }

    .section-title {
        font-family: 'Manrope', sans-serif;
        color: var(--ink);
        font-size: 18px;
        font-weight: 800;
        letter-spacing: -.35px;
        margin: 8px 0 12px 0;
    }

    .surface-card {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 20px 21px;
        box-shadow: 0 5px 18px rgba(23,36,58,.035);
        height: 100%;
    }

    .metric-label {
        color: var(--muted);
        font-size: 12px;
        font-weight: 600;
        margin-bottom: 9px;
    }

    .metric-value {
        color: var(--ink);
        font-family: 'Manrope', sans-serif;
        font-size: 29px;
        font-weight: 800;
        letter-spacing: -.9px;
        line-height: 1.1;
    }

    .metric-note {
        color: #8794a8;
        font-size: 11px;
        margin-top: 8px;
    }

    .metric-icon {
        width: 35px;
        height: 35px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: var(--blue-soft);
        border-radius: 10px;
        font-size: 17px;
        margin-bottom: 15px;
    }

    .welcome-panel {
        background: linear-gradient(115deg, #172b50 0%, #244a91 55%, #315efb 100%);
        border-radius: 19px;
        padding: 27px 30px;
        color: white;
        margin-bottom: 22px;
        box-shadow: 0 12px 28px rgba(35,69,137,.15);
    }

    .welcome-panel h2 {
        font-family: 'Manrope', sans-serif;
        color: white;
        font-size: 24px;
        font-weight: 800;
        letter-spacing: -.6px;
        margin: 0 0 7px 0;
    }

    .welcome-panel p {
        color: #dce6ff;
        font-size: 13px;
        margin: 0;
    }

    .status-pill {
        display: inline-block;
        border-radius: 999px;
        padding: 5px 10px;
        font-size: 11px;
        font-weight: 700;
        background: #e9f8f0;
        color: #18834c;
    }

    .status-pill.offline {
        background: #fff1f0;
        color: #c33d35;
    }

    .chat-intro {
        background: white;
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 18px;
    }

    .chat-intro strong {
        color: var(--ink);
        font-family: 'Manrope', sans-serif;
        font-size: 16px;
    }

    .chat-intro p {
        color: var(--muted);
        font-size: 13px;
        margin: 5px 0 0 0;
    }

    [data-testid="stChatMessage"] {
        background: white;
        border: 1px solid var(--line);
        border-radius: 15px;
        padding: 14px 16px;
        box-shadow: 0 3px 12px rgba(23,36,58,.025);
    }

    [data-testid="stChatInput"] {
        border-radius: 14px;
    }

    .stButton > button, .stDownloadButton > button {
        border-radius: 10px;
        min-height: 42px;
        font-weight: 700;
        border: 1px solid #dce4f2;
        transition: all .18s ease;
    }

    .stButton > button[kind="primary"] {
        background: var(--blue);
        border-color: var(--blue);
    }

    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: var(--blue);
        color: var(--blue);
        transform: translateY(-1px);
    }

    div[data-testid="stTextInput"] input,
    div[data-testid="stNumberInput"] input,
    div[data-testid="stSelectbox"] div[data-baseweb="select"] {
        border-radius: 10px;
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid var(--line);
        padding: 15px 17px;
        border-radius: 14px;
    }

    div[data-testid="stMetric"] label {
        color: var(--muted);
    }

    hr {
        border-color: var(--line);
    }

    .footer-note {
        color: #98a3b4;
        font-size: 11px;
        text-align: center;
        padding: 22px 0 5px 0;
    }

    @media (max-width: 700px) {
        .welcome-panel { padding: 22px; }
        .page-title { font-size: 27px; }
        .surface-card { padding: 16px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# DATA + MODEL
# =========================================================
DATA_FILE = "placements_dataset.csv.xlsx"
MODEL_NAME = "gemini-3.1-flash-lite"


@st.cache_data
def load_data():
    frame = pd.read_excel(DATA_FILE)

    required = ["CGPA", "CTC"]
    missing = [
        column for column in required
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {', '.join(missing)}"
        )

    for column in ["CGPA", "CTC", "Intakes"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(
                frame[column],
                errors="coerce"
            )

    frame = frame.dropna(subset=["CGPA", "CTC"]).copy()

    return frame


@st.cache_resource
def train_package_model(frame):
    model = LinearRegression()
    model.fit(frame[["CGPA"]], frame["CTC"])
    return model


try:
    data = load_data()
    model = train_package_model(data)
    data_error = None

except Exception as exc:
    data = pd.DataFrame()
    model = None
    data_error = str(exc)


# =========================================================
# GEMINI CONNECTION
# =========================================================
@st.cache_resource
def get_gemini_client(api_key):
    return genai.Client(api_key=api_key)


try:
    api_key = st.secrets["GEMINI_API_KEY"]
    client = get_gemini_client(api_key)

    gemini_ready = True
    gemini_error = None

except Exception as exc:
    client = None
    gemini_ready = False
    gemini_error = str(exc)


# =========================================================
# SHARED HELPERS
# =========================================================
def page_header(eyebrow, title, subtitle):

    st.markdown(
        f"""
        <div class="page-eyebrow">{html.escape(eyebrow)}</div>
        <div class="page-title">{html.escape(title)}</div>
        <div class="page-subtitle">{html.escape(subtitle)}</div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(icon, label, value, note):

    st.markdown(
        f"""
        <div class="surface-card">
            <div class="metric-icon">{icon}</div>
            <div class="metric-label">{html.escape(str(label))}</div>
            <div class="metric-value">{html.escape(str(value))}</div>
            <div class="metric-note">{html.escape(str(note))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# DATASET QUERY ENGINE
# =========================================================
def dataset_query(question):

    if data.empty:
        return None

    text = question.lower()

    # Highest package
    if any(word in text for word in ["highest", "maximum", "max"]):

        row = data.loc[data["CTC"].idxmax()]
        company = row.get("Company", "Not available")

        return (
            f"**Highest package:** {row['CTC']:.2f} LPA  \n"
            f"**Company:** {company}"
        )

    # Average package
    if "average package" in text or "average salary" in text:

        branch = next(
            (
                b for b in ["CSE", "ISE", "ECE", "MECH"]
                if b.lower() in text
            ),
            None
        )

        subset = data

        if branch and "Branches" in data.columns:

            subset = data[
                data["Branches"].astype(str).str.contains(
                    branch,
                    case=False,
                    na=False
                )
            ]

            if subset.empty:
                return f"No placement records were found for {branch}."

        if branch:
            return (
                f"**Average package for {branch}:** "
                f"{subset['CTC'].mean():.2f} LPA"
            )

        return (
            f"**Average package across the dataset:** "
            f"{subset['CTC'].mean():.2f} LPA"
        )

    # CGPA eligibility
    if "cgpa" in text or "gpa" in text:

        numbers = re.findall(r"\d+(?:\.\d+)?", text)

        if numbers:

            value = float(numbers[0])

            if any(
                word in text
                for word in ["above", "greater", "more", "at least"]
            ):
                subset = data[data["CGPA"] >= value]

            elif any(
                word in text
                for word in ["below", "less", "under"]
            ):
                subset = data[data["CGPA"] <= value]

            else:
                subset = data[data["CGPA"] >= value]

            if subset.empty:
                return (
                    f"No records matched the CGPA condition of {value:g}."
                )

            cols = [
                c for c in ["Company", "CGPA", "CTC"]
                if c in subset.columns
            ]

            return (
                "**Matching placement records**\n\n"
                + subset[cols].head(15).to_markdown(index=False)
            )

    # Internship queries
    if "intern" in text and "Role" in data.columns:

        subset = data[
            data["Role"].astype(str).str.contains(
                "INTERN",
                case=False,
                na=False
            )
        ]

        if subset.empty:
            return "No internship roles were found in the available dataset."

        companies = (
            subset["Company"].dropna().astype(str).unique().tolist()
            if "Company" in subset.columns
            else []
        )

        return (
            "**Companies offering internship roles:** "
            + (", ".join(companies) if companies else "Company names unavailable")
        )

    # Branch queries
    branch = next(
        (
            b for b in ["CSE", "ISE", "ECE", "MECH"]
            if b.lower() in text
        ),
        None
    )

    if branch and "Branches" in data.columns:

        subset = data[
            data["Branches"].astype(str).str.contains(
                branch,
                case=False,
                na=False
            )
        ]

        if subset.empty:
            return f"No records found for {branch}."

        cols = [
            c for c in ["Company", "Branches", "CTC"]
            if c in subset.columns
        ]

        return (
            f"**Companies associated with {branch}**\n\n"
            + subset[cols].head(15).to_markdown(index=False)
        )

    # Top packages
    if "top" in text or "highest paying" in text:

        cols = [
            c for c in ["Company", "CTC"]
            if c in data.columns
        ]

        subset = (
            data.sort_values("CTC", ascending=False)[cols]
            .head(5)
        )

        return (
            "**Top 5 packages in the dataset**\n\n"
            + subset.to_markdown(index=False)
        )

    # Most students hired
    if (
        any(word in text for word in ["hired", "most students", "intakes"])
        and "Intakes" in data.columns
    ):

        row = data.loc[data["Intakes"].idxmax()]
        company = row.get("Company", "Not available")

        return (
            f"**Highest intake:** {company}  \n"
            f"**Students hired:** {row['Intakes']:g}"
        )

    # Salary threshold
    if any(word in text for word in ["lpa", "salary", "package"]):

        numbers = re.findall(r"\d+(?:\.\d+)?", text)

        if numbers:

            value = float(numbers[0])

            subset = data[data["CTC"] >= value]

            cols = [
                c for c in ["Company", "CTC"]
                if c in subset.columns
            ]

            if subset.empty:
                return (
                    f"No companies in this dataset have a listed "
                    f"package of {value:g} LPA or above."
                )

            return (
                f"**Companies offering {value:g} LPA and above**\n\n"
                + subset[cols].head(20).to_markdown(index=False)
            )

    return None


# =========================================================
# GEMINI CHATBOT
# =========================================================
def gemini_response(question, history):

    if not gemini_ready:
        raise RuntimeError(
            "Gemini is not connected. Check .streamlit/secrets.toml."
        )

    context = f"""
You are Elevate, a professional AI placement and career guidance
assistant for college students.

Help with:
1. Placement preparation.
2. Technical interview preparation.
3. HR interview questions.
4. Resume improvement.
5. Career guidance.
6. Skill-gap analysis.
7. Communication skills.
8. Internship preparation.

Be friendly, clear, structured and educational.
Never guarantee placement outcomes.
Never invent company, salary, CGPA or placement statistics.
Exact placement facts must come from the application's placement dataset.
If the dataset does not contain an answer, say so.

Dataset rows: {len(data)}.
Dataset columns: {", ".join(data.columns.tolist()) if not data.empty else "Unavailable"}.
"""

    conversation = context + "\n\n"

    for message in history[-10:]:

        role = (
            "Student"
            if message["role"] == "user"
            else "Assistant"
        )

        conversation += (
            f"{role}: {message['content']}\n\n"
        )

    conversation += f"Student: {question}\nAssistant:"

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=conversation
    )

    return response.text or "I couldn't generate a response. Please try again."


def run_chat(question):

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    try:

        answer = dataset_query(question)

        if answer is None:
            answer = gemini_response(
                question,
                st.session_state.messages[:-1]
            )

    except Exception as exc:
        answer = f"I ran into an issue: {exc}"

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================
with st.sidebar:

    st.markdown(
        """
        <div class="brand-lockup">
            <div class="brand-mark">🎓</div>
            <div>
                <div class="brand-name">elevate</div>
                <div class="brand-sub">AI placement platform</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("**WORKSPACE**")

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "AI Career Assistant",
            "Placement Insights",
            "Package Estimator"
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("**SYSTEM STATUS**")

    if gemini_ready:

        st.markdown(
            '<span class="status-pill">● Gemini connected</span>',
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            '<span class="status-pill offline">● Gemini unavailable</span>',
            unsafe_allow_html=True
        )

        st.caption("Check your API key in .streamlit/secrets.toml")

    if data_error:

        st.error("Dataset could not be loaded.")
        st.caption(data_error)

    else:

        st.caption(f"{len(data):,} placement records loaded")

    st.markdown("---")
    st.caption("Built to support smarter placement preparation.")


# =========================================================
# OVERVIEW PAGE
# =========================================================
if page == "Overview":

    page_header(
        "STUDENT CAREER WORKSPACE",
        "Your placement journey, in one place.",
        "Explore placement trends, get AI-powered guidance and understand your career readiness.",
    )

    st.markdown(
        """
        <div class="welcome-panel">
            <h2>Make your next career move with confidence.</h2>
            <p>
                Use placement data and AI guidance to prepare smarter,
                identify opportunities and build job-ready skills.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if data_error:

        st.error(f"Dataset error: {data_error}")

    elif not data.empty:

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card(
                "▦",
                "Placement records",
                f"{len(data):,}",
                "Rows in your dataset"
            )

        with c2:
            metric_card(
                "₹",
                "Highest package",
                f"{data['CTC'].max():.2f} LPA",
                "Maximum listed CTC"
            )

        with c3:
            metric_card(
                "↗",
                "Average package",
                f"{data['CTC'].mean():.2f} LPA",
                "Across available records"
            )

        with c4:

            company_count = (
                data["Company"].nunique()
                if "Company" in data.columns
                else "—"
            )

            metric_card(
                "◈",
                "Companies",
                f"{company_count:,}" if isinstance(company_count, int) else company_count,
                "Unique company names"
            )

        st.markdown(
            "<div style='height:14px'></div>",
            unsafe_allow_html=True
        )

        left, right = st.columns([1.45, 1])

        with left:

            st.markdown(
                '<div class="section-title">Package distribution</div>',
                unsafe_allow_html=True
            )

            fig = px.histogram(
                data,
                x="CTC",
                nbins=18,
                labels={"CTC": "Package (LPA)"}
            )

            fig.update_traces(
                marker_color="#4169f5",
                marker_line_width=0
            )

            fig.update_layout(
                paper_bgcolor="white",
                plot_bgcolor="white",
                height=310,
                margin=dict(l=15, r=15, t=15, b=15),
                font=dict(family="DM Sans", color="#718096"),
                xaxis=dict(showgrid=False),
                yaxis=dict(gridcolor="#edf1f7"),
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with right:

            st.markdown(
                '<div class="section-title">Quick actions</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="surface-card">',
                unsafe_allow_html=True
            )

            st.write("**AI Career Assistant**")

            st.caption(
                "Get interview preparation, resume tips and personalized career guidance."
            )

            if st.button(
                "Open AI assistant",
                use_container_width=True,
                type="primary"
            ):

                st.session_state["nav_target"] = "AI Career Assistant"
                st.rerun()

            st.divider()

            st.write("**Package Estimator**")

            st.caption(
                "Explore a simple CGPA-based package estimate from your dataset."
            )

            if st.button(
                "Estimate package",
                use_container_width=True
            ):

                st.session_state["nav_target"] = "Package Estimator"
                st.rerun()

            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(
            "<div style='height:12px'></div>",
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-title">Highest package records</div>',
            unsafe_allow_html=True
        )

        columns = [
            c for c in ["Company", "Role", "Branches", "CGPA", "CTC"]
            if c in data.columns
        ]

        st.dataframe(
            data.sort_values("CTC", ascending=False)[columns].head(8),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("Add your placement Excel file to get started.")


# =========================================================
# AI CHATBOT PAGE
# =========================================================
elif page == "AI Career Assistant":

    page_header(
        "GENERATIVE AI",
        "AI Career Assistant",
        "A conversational assistant for placement preparation, interviews and career decisions.",
    )

    status_text = (
        "Connected to Gemini"
        if gemini_ready
        else "Gemini connection required"
    )

    st.markdown(
        f"""
        <div class="chat-intro">
            <strong>👋 Hello! I'm your placement companion.</strong>
            <p>
                {status_text}.
                Ask a question or choose a prompt below to get started.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    prompt_cols = st.columns(3)

    suggested = [
        "How should I prepare for an HR interview?",
        "Create a 30-day DSA preparation plan.",
        "What are the highest packages in the dataset?",
    ]

    for col, prompt in zip(prompt_cols, suggested):

        with col:

            if st.button(
                prompt,
                use_container_width=True,
                key=f"suggest_{prompt}"
            ):

                run_chat(prompt)
                st.rerun()

    chat_area = st.container()

    with chat_area:

        if not st.session_state.messages:

            st.markdown(
                """
                <div class="surface-card" style="text-align:center;padding:30px 20px;">
                    <div style="font-size:30px;margin-bottom:8px;">✦</div>
                    <strong style="font-family:Manrope;color:#17243a;">
                        What would you like to work on today?
                    </strong>
                    <p style="color:#718096;font-size:13px;margin-top:7px;">
                        Ask about interviews, technical skills, resumes,
                        career paths or placement trends.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        for message in st.session_state.messages:

            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    question = st.chat_input(
        "Message your AI career assistant..."
    )

    if question:

        run_chat(question)
        st.rerun()

    if st.session_state.messages:

        if st.button(
            "Clear conversation",
            key="clear_conversation"
        ):

            st.session_state.messages = []
            st.rerun()


# =========================================================
# PLACEMENT INSIGHTS PAGE
# =========================================================
elif page == "Placement Insights":

    page_header(
        "DATA EXPLORATION",
        "Placement insights",
        "Explore company, salary and eligibility information available in your placement dataset.",
    )

    if data_error:

        st.error(f"Dataset error: {data_error}")

    elif data.empty:

        st.warning("No placement data is available.")

    else:

        col1, col2 = st.columns(2)

        with col1:

            if "Branches" in data.columns:

                branches = sorted(
                    data["Branches"].dropna().astype(str).unique().tolist()
                )

                selected_branch = st.selectbox(
                    "Filter by branch",
                    ["All branches"] + branches
                )

            else:

                selected_branch = "All branches"

        with col2:

            min_package = float(data["CTC"].min())
            max_package = float(data["CTC"].max())

            package_range = st.slider(
                "Package range (LPA)",
                min_value=min_package,
                max_value=max_package,
                value=(min_package, max_package),
            )

        filtered = data.copy()

        if (
            selected_branch != "All branches"
            and "Branches" in filtered.columns
        ):

            filtered = filtered[
                filtered["Branches"].astype(str).str.contains(
                    selected_branch,
                    case=False,
                    na=False
                )
            ]

        filtered = filtered[
            filtered["CTC"].between(
                package_range[0],
                package_range[1]
            )
        ]

        a, b, c = st.columns(3)

        with a:

            metric_card(
                "▦",
                "Matching records",
                f"{len(filtered):,}",
                "Based on selected filters"
            )

        with b:

            metric_card(
                "₹",
                "Average package",
                f"{filtered['CTC'].mean():.2f} LPA" if not filtered.empty else "—",
                "Filtered average"
            )

        with c:

            metric_card(
                "↗",
                "Highest package",
                f"{filtered['CTC'].max():.2f} LPA" if not filtered.empty else "—",
                "Filtered maximum"
            )

        st.markdown(
            "<div style='height:14px'></div>",
            unsafe_allow_html=True
        )

        if not filtered.empty:

            left, right = st.columns(2)

            with left:

                st.markdown(
                    '<div class="section-title">Packages by company</div>',
                    unsafe_allow_html=True
                )

                if "Company" in filtered.columns:

                    company_data = (
                        filtered.groupby("Company", as_index=False)["CTC"]
                        .max()
                        .nlargest(10, "CTC")
                    )

                    fig = px.bar(
                        company_data,
                        x="CTC",
                        y="Company",
                        orientation="h",
                        labels={"CTC": "Package (LPA)"}
                    )

                    fig.update_traces(
                        marker_color="#4169f5"
                    )

                    fig.update_layout(
                        paper_bgcolor="white",
                        plot_bgcolor="white",
                        height=350,
                        margin=dict(l=10, r=10, t=10, b=10),
                        yaxis=dict(categoryorder="total ascending"),
                        font=dict(family="DM Sans", color="#718096")
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

            with right:

                st.markdown(
                    '<div class="section-title">CGPA and package relationship</div>',
                    unsafe_allow_html=True
                )

                fig = px.scatter(
                    filtered,
                    x="CGPA",
                    y="CTC",
                    hover_data=["Company"] if "Company" in filtered.columns else None,
                    labels={"CTC": "Package (LPA)"}
                )

                fig.update_traces(
                    marker_color="#4169f5",
                    opacity=.7
                )

                fig.update_layout(
                    paper_bgcolor="white",
                    plot_bgcolor="white",
                    height=350,
                    margin=dict(l=10, r=10, t=10, b=10),
                    font=dict(family="DM Sans", color="#718096"),
                    xaxis=dict(showgrid=False),
                    yaxis=dict(gridcolor="#edf1f7")
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.markdown(
                '<div class="section-title">Placement records</div>',
                unsafe_allow_html=True
            )

            st.dataframe(
                filtered,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download filtered data as CSV",
                data=filtered.to_csv(index=False).encode("utf-8"),
                file_name="placement_insights.csv",
                mime="text/csv",
            )

        else:

            st.info("No records match the selected filters.")


# =========================================================
# PACKAGE ESTIMATOR PAGE
# =========================================================
elif page == "Package Estimator":

    page_header(
        "MACHINE LEARNING",
        "Package estimator",
        "Explore a statistical package estimate using the Linear Regression model trained on your dataset.",
    )

    if model is None:

        st.error(
            f"Package model is unavailable. {data_error or ''}"
        )

    else:

        left, right = st.columns(
            [1, 1.15],
            gap="large"
        )

        with left:

            st.markdown(
                '<div class="surface-card">',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="section-title">Student academic profile</div>',
                unsafe_allow_html=True
            )

            cgpa_input = st.number_input(
                "Your current CGPA",
                min_value=0.0,
                max_value=10.0,
                value=7.0,
                step=0.1,
                format="%.2f",
            )

            st.caption(
                "Enter a CGPA between 0.00 and 10.00."
            )

            predict_clicked = st.button(
                "Calculate estimate",
                type="primary",
                use_container_width=True
            )

            st.markdown("</div>", unsafe_allow_html=True)

        with right:

            st.markdown(
                '<div class="surface-card">',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="section-title">Your estimate</div>',
                unsafe_allow_html=True
            )

            if predict_clicked:

                prediction = float(
                    model.predict(
                        np.array([[cgpa_input]])
                    )[0]
                )

                prediction = max(0.0, prediction)

                st.markdown(
                    f"""
                    <div style="font-family:Manrope;font-size:42px;
                    font-weight:800;color:#315efb;letter-spacing:-1px;
                    margin:18px 0 4px 0;">
                        {prediction:.2f}
                        <span style="font-size:17px;color:#718096;">LPA</span>
                    </div>

                    <div style="color:#718096;font-size:13px;">
                        Estimated package for a CGPA of {cgpa_input:.2f}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.progress(
                    min(max(cgpa_input / 10, 0), 1)
                )

            else:

                st.markdown(
                    """
                    <div style="padding:26px 0;text-align:center;">
                        <div style="font-size:32px;">📈</div>
                        <div style="font-family:Manrope;font-weight:700;
                        color:#17243a;margin-top:8px;">
                            Your result will appear here
                        </div>
                        <div style="color:#718096;font-size:12px;
                        margin-top:5px;">
                            Enter your CGPA and calculate your estimate.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("</div>", unsafe_allow_html=True)

        st.info(
            "Important: This is a basic statistical estimate from a "
            "Linear Regression model using CGPA as its input. "
            "It is not a placement probability, an offer prediction "
            "or a guaranteed salary."
        )


# =========================================================
# FOOTER
# =========================================================
st.markdown(
    """
    <div class="footer-note">
        ELEVATE · AI PLACEMENT ASSISTANT · STUDENT CAREER SUPPORT
    </div>
    """,
    unsafe_allow_html=True
)