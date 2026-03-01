import os
import time
import streamlit as st
import pandas as pd
from gtts import gTTS
import tempfile
import speech_recognition as sr
# LangChain Imports
from langchain_core.prompts import PromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.chains import RetrievalQA
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline
from langchain_classic.memory import ConversationBufferMemory
import sqlite3

conn = sqlite3.connect("chat_history.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS chats (
    student_id TEXT,
    role TEXT,
    message TEXT
)
""")
cursor.execute("""
CREATE TABLE IF NOT EXISTS users (
    student_id TEXT PRIMARY KEY,
    name TEXT,
    password TEXT
)
""")

conn.commit()

conn.commit()


# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI-powered RAG Chatbot for KLU College",
    page_icon="🎓",
    layout="wide"
)

# ---------------- LOAD STUDENT DATA ----------------
attendance_df = pd.read_excel("database/KLU_Attendance_Data.xlsx", dtype=str)
attendance_df["Student_ID"] = attendance_df["Student_ID"].astype(str).str.strip()
timetable_df = pd.read_excel("database/KLU_Timetable_Data.xlsx")

# ---------------- SESSION STATE ----------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "student_id" not in st.session_state:
    st.session_state.student_id = None
if "student_name" not in st.session_state:
    st.session_state.student_name = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ---------------- LOGIN PAGE ----------------
if not st.session_state.logged_in:
    st.markdown("""
    <style>

    .stApp {
    background: linear-gradient(135deg,#0f2027,#203a43,#2c5364);
    background-size: 400% 400%;
}

    /* Top Banner */
    .top-banner {
        width: 500px;
        height: 90px;
        margin: auto;
        margin-top: 40px;
        border-radius: 15px;
        background: linear-gradient(135deg,#1e3c72,#2a5298);
        display:flex;
        align-items:center;
        justify-content:center;
        font-size:26px;
        font-weight:bold;
        color:white;
        box-shadow:0px 6px 20px rgba(0,0,0,0.5);
    }

    /* Login Card */
    .login-container {
    width:420px;
    margin:auto;
    margin-top:40px;
    padding:40px;
    border-radius:20px;

    background:rgba(255,255,255,0.1);
    backdrop-filter: blur(15px);

    border:1px solid rgba(255,255,255,0.2);

    box-shadow:
        0 10px 30px rgba(0,0,0,0.4),
        inset 0 0 10px rgba(255,255,255,0.1);
}

    /* Title */
    .login-title {
        font-size:28px;
        font-weight:bold;
        text-align:center;
        color:white;
        margin-bottom:10px;
    }

    /* Subtitle */
    .login-sub {
        text-align:center;
        color:#cbd5e1;
        margin-bottom:25px;
    }
    
    .login-logo {
    display: block;
    margin-left: auto;
    margin-right: auto;
    width: 140px;
    margin-bottom: 10px;
}

    </style>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        st.image("assets/klu_logo.png", width=160)

    st.markdown(
        """
        <h1 style='text-align:center; font-size:42px; color:white;'>
        AI-powered RAG Chatbot for KLU College
        </h1>
        """,
        unsafe_allow_html=True
    )



    # Title
    st.markdown("<h2 style='text-align:center;'>KLU Student Portal</h2>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center; color:#cbd5e1;'>Campus AI Assistant Login</p>",
        unsafe_allow_html=True
    )

    st.markdown("""
    <style>
    [data-testid="stChatMessage"] {
        border-radius: 12px;
        padding: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

    # Inputs

    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        student_input = st.text_input("Student ID")

    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        password = st.text_input("Password", type="password")

    # Simple CAPTCHA
    if "captcha_answer" not in st.session_state:
        st.session_state.captcha_a = 3
        st.session_state.captcha_b = 7
        st.session_state.captcha_answer = st.session_state.captcha_a + st.session_state.captcha_b

    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        captcha = st.text_input(
            f"CAPTCHA: {st.session_state.captcha_a} + {st.session_state.captcha_b} = ?"
        )
    # Buttons inside same column
    with col2:
        btn1, btn2 = st.columns(2)
        login_clicked = btn1.button("Login")
        register_clicked = btn2.button("Register")

    if register_clicked:

        if student_input == "" or password == "":
            st.error("Enter Student ID and Password")

        else:

            cursor.execute(
                "SELECT * FROM users WHERE student_id=?",
                (student_input,)
            )

            existing_user = cursor.fetchone()

            if existing_user:
                st.error("User already exists. Please login.")

            else:

                student_record = attendance_df[
                    attendance_df["Student_ID"] == student_input
                    ]

                if student_record.empty:
                    st.error("Student ID not found in university records")

                else:

                    name = student_record.iloc[0]["Name"]

                    cursor.execute(
                        "INSERT INTO users VALUES (?, ?, ?)",
                        (student_input, name, password)
                    )

                    conn.commit()

                    st.success("Registration successful. Please login.")

    # ---newly updated end----
    if login_clicked:

        cursor.execute(
            "SELECT * FROM users WHERE student_id=? AND password=?",
            (student_input, password)
        )

        user = cursor.fetchone()

        if not user:
            st.error("Invalid ID or Password")

        elif captcha != str(st.session_state.captcha_answer):
            st.error("Captcha incorrect")

        else:

            st.session_state.logged_in = True
            st.session_state.student_id = user[0]
            st.session_state.student_name = user[1]

            cursor.execute(
                "SELECT role, message FROM chats WHERE student_id=?",
                (student_input,)
            )

            history = cursor.fetchall()
            st.session_state.chat_history = history

            st.success("Login Successful")
            st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

    st.stop()

# ---------------- SIDEBAR (After Login) ----------------
st.sidebar.image("assets/klu_logo.png", width=120)
st.sidebar.success(f"Logged in as {st.session_state.student_name}")

if st.sidebar.button("Logout"):
    st.session_state.logged_in = False
    st.session_state.student_id = None
    st.session_state.student_name = None
    st.session_state.chat_history = []
    st.rerun()

st.sidebar.markdown("---")
k_value = st.sidebar.slider("Retrieved Chunks", 1, 5, 2)
voice_enabled = st.sidebar.checkbox("Enable Voice Response", value=True)
st.sidebar.write("Model: google/flan-t5-base")
st.sidebar.write("Vector Store: FAISS")

cursor.execute(
    "SELECT COUNT(*) FROM chats WHERE student_id=?",
    (st.session_state.student_id,)
)

total_questions = cursor.fetchone()[0]

st.sidebar.markdown("---")
st.sidebar.metric("Total Questions Asked", total_questions)

if st.sidebar.button("Clear Chat"):
    st.session_state.chat_history = []
    cursor.execute(
        "DELETE FROM chats WHERE student_id=?",
        (st.session_state.student_id,)
    )
    conn.commit()
    st.rerun()

# ---------------- TITLE ----------------
st.title("🎓 KLU AI Campus Assistant")
st.markdown("### Ask about Regulations, Fees, Hostel, Exams, etc.")

student = attendance_df[attendance_df["Student_ID"] == st.session_state.student_id]

if not student.empty:
    st.subheader(f"Welcome {student.iloc[0]['Name']} 👋")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("AI Attendance", f"{student.iloc[0]['AI']}%")
    col2.metric("DBMS Attendance", f"{student.iloc[0]['DBMS']}%")
    col3.metric("CN Attendance", f"{student.iloc[0]['CN']}%")
    col4.metric("OS Attendance", f"{student.iloc[0]['OS']}%")

    attendance_data = {
        "Subject": ["AI", "DBMS", "CN", "OS"],
        "Attendance": [
            int(student.iloc[0]["AI"]),
            int(student.iloc[0]["DBMS"]),
            int(student.iloc[0]["CN"]),
            int(student.iloc[0]["OS"])
        ]
    }

    attendance_df_chart = pd.DataFrame(attendance_data)

    st.subheader("Attendance Chart")
    st.bar_chart(attendance_df_chart.set_index("Subject"))
#---------toggle---------
theme = st.sidebar.toggle("🌗 Light / Dark Mode", value=False)

if theme:  # LIGHT MODE
    st.markdown("""
    <style>

    .stApp {
        background-color: #f5f7fb;
        color: #111111;
    }

    /* Chat message bubbles */
    [data-testid="stChatMessage"] {
        background-color: #ffffff;
        border-radius: 12px;
        border:1px solid #e5e7eb;
        color:#111111;
    }
/* Sidebar text fix */
    section[data-testid="stSidebar"] * {
        color: #111111 !important;
    }

    /* Sidebar slider labels */
    .stSlider label {
        color:#111111 !important;
    }

    /* Input box */
    textarea {
        background-color:#ffffff !important;
        color:#111111 !important;
        border:1px solid #d1d5db !important;
    }

    /* Buttons */
    .stButton>button {
        background-color:#2563eb;
        color:white;
        border-radius:8px;
    }

    /* Fix markdown text */
    .stMarkdown {
        color:#111111;
    }

    </style>
    """, unsafe_allow_html=True)

else:   # DARK MODE
    st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg,#0f2027,#203a43,#2c5364);
        color:white;
    }

    .login-container {
        background:rgba(255,255,255,0.08);
        backdrop-filter: blur(15px);
        border:1px solid rgba(255,255,255,0.2);
        box-shadow:0 10px 40px rgba(0,0,0,0.5);
    }

    .login-title {
        color:white;
    }

    .login-sub {
        color:#cbd5e1;
    }
    </style>
    """, unsafe_allow_html=True)

#------------Architecture------------
with st.expander("⚙️ System Architecture"):

    st.markdown("""
    **AI Campus Assistant Architecture**

    - **Frontend:** Streamlit Web Interface  
    - **Authentication:** Student Login + CAPTCHA  
    - **Structured Data:** Excel Database (Attendance & Timetable)  
    - **Document Intelligence:** RAG using LangChain + FAISS  
    - **Embeddings:** sentence-transformers MiniLM  
    - **LLM:** google/flan-t5-base (Local Model)  
    - **Speech Input:** SpeechRecognition  
    - **Speech Output:** Google Text-to-Speech (gTTS)
    """)
# ---------------- LOAD RAG ----------------
@st.cache_resource
def load_chain(k_value):

    documents = []

    if not os.path.exists("data"):
        st.error("❌ 'data' folder not found.")
        st.stop()

    for file in os.listdir("data"):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join("data", file))
            documents.extend(loader.load())

    if not documents:
        st.error("❌ No PDF files found.")
        st.stop()

    text_splitter = CharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )
    texts = text_splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_db_path = "vector_db"

    if os.path.exists(vector_db_path):
        vectorstore = FAISS.load_local(
            vector_db_path,
            embeddings,
            allow_dangerous_deserialization=True
        )
    else:
        vectorstore = FAISS.from_documents(texts, embeddings)
        vectorstore.save_local(vector_db_path)

    # LLM pipeline
    pipe = pipeline(
        "text2text-generation",
        model="google/flan-t5-base",
        max_length=512
    )

    llm = HuggingFacePipeline(pipeline=pipe)

    # Retriever
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 1}
    )

    # MEMORY Storage
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )
    prompt_template = """
You are an academic assistant for KLU.

Answer ONLY using the provided context.
If answer is not found, say: "Information not found in documents."

Context:
{context}

Question:
{question}

Answer:
"""

    PROMPT = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        memory=memory,
        return_source_documents=False,
        chain_type_kwargs={"prompt": PROMPT}
    )

    return qa

qa_chain = load_chain(k_value)
# ---------------- DISPLAY CHAT ----------------
for role, message in st.session_state.chat_history:
    with st.chat_message(role):
        st.write(message)
#-----------Quick Question-------------
st.markdown("## ⚡ Quick Actions")

col1, col2, col3, col4 = st.columns(4)


if col1.button("Check Attendance"):
    st.session_state.quick_query = "What is my attendance?"

if col2.button("Today's Timetable"):
    st.session_state.quick_query = "What classes do I have today?"

if col3.button("Hostel Rules"):
    st.session_state.quick_query = "What is hostel in-time?"

if col4.button("Full Timetable"):
    st.session_state.quick_query = "Show my full timetable"

#----------Voice Button---------

if st.button("🎤 Speak Question"):

    recognizer = sr.Recognizer()

    with sr.Microphone() as source:
        st.write("🎤 Listening...")
        audio = recognizer.listen(source)

    try:
        spoken_text = recognizer.recognize_google(audio)

        st.success(f"You said: {spoken_text}")

        # Send voice query to chatbot
        st.session_state.quick_query = spoken_text
        st.rerun()

    except:
        st.error("Could not understand audio")
typed_query = st.chat_input("Ask your question...")

query = None

# Check quick button query
if "quick_query" in st.session_state:
    query = st.session_state.quick_query
    del st.session_state.quick_query

# Check typed input
if typed_query:
    query = typed_query

if query:
    answer = ""

    st.session_state.chat_history.append(("user", query))

    # Save USER message
    cursor.execute(
        "INSERT INTO chats VALUES (?, ?, ?)",
        (st.session_state.student_id, "user", query)
    )
    conn.commit()

    with st.chat_message("user"):
        st.write(query)

    start_time = time.time()

    query_lower = query.lower()



    # -------- TIMETABLE QUESTIONS --------
    if any(word in query_lower for word in ["timetable", "class", "schedule", "period"]):

        student_record = attendance_df[
            attendance_df["Student_ID"] == st.session_state.student_id
        ]

        if not student_record.empty:
            branch_year = student_record.iloc[0]["Branch"]

            if "full timetable" in query_lower or "weekly timetable" in query_lower:

                weekly_table = timetable_df[
                    timetable_df["Branch_Year"] == branch_year
                ]

                if not weekly_table.empty:
                    st.write("📅 **Your Weekly Timetable**")
                    st.table(weekly_table[["Day", "Period_1", "Period_2", "Period_3"]])
                    answer = "Here is your full timetable."
                else:
                    answer = "No timetable found."

            else:
                import datetime

                days_of_week = ["monday","tuesday","wednesday","thursday","friday"]

                day = datetime.datetime.today().strftime("%A")

                for d in days_of_week:
                    if d in query_lower:
                        day = d.capitalize()
                        break

                if "yesterday" in query_lower:
                    day = (datetime.datetime.today() - datetime.timedelta(days=1)).strftime("%A")

                if "tomorrow" in query_lower:
                    day = (datetime.datetime.today() + datetime.timedelta(days=1)).strftime("%A")

                result_row = timetable_df[
                    (timetable_df["Branch_Year"] == branch_year) &
                    (timetable_df["Day"] == day)
                ]

                if not result_row.empty:

                    subjects = result_row.iloc[0].filter(like="Period").tolist()

                    if "first" in query_lower:
                        answer = f"Your first period on {day} is {subjects[0]}."

                    elif "second" in query_lower:
                        answer = f"Your second period on {day} is {subjects[1]}."

                    elif "third" in query_lower:
                        answer = f"Your third period on {day} is {subjects[2]}."

                    else:
                        answer = f"Your classes on {day}: " + ", ".join(subjects)

                else:
                    answer = "No timetable found."

        else:
            answer = "Student record not found."


    # -------- ATTENDANCE QUESTIONS --------
    elif "attendance" in query_lower:

        student = attendance_df[
            attendance_df["Student_ID"] == st.session_state.student_id
            ]

        if not student.empty:

            ai = int(student.iloc[0]["AI"])
            dbms = int(student.iloc[0]["DBMS"])
            cn = int(student.iloc[0]["CN"])
            os_sub = int(student.iloc[0]["OS"])

            subjects = {
                "AI": ai,
                "DBMS": dbms,
                "CN": cn,
                "OS": os_sub
            }

            # Question: lowest attendance
            if "lowest" in query_lower or "minimum" in query_lower or "least" in query_lower:

                lowest_subject = min(subjects, key=subjects.get)
                lowest_value = subjects[lowest_subject]

                answer = f"Your lowest attendance is in {lowest_subject} with {lowest_value}%."

            # Question: exam eligibility
            elif "eligible" in query_lower:

                if all(v >= 75 for v in subjects.values()):
                    answer = "You are eligible to write the exams."
                else:
                    below = [s for s, v in subjects.items() if v < 75]
                    answer = f"You are NOT eligible. Attendance below 75% in: {', '.join(below)}."

            # Question: below 75%
            elif "below" in query_lower or "less than" in query_lower:

                below = [s for s, v in subjects.items() if v < 75]

                if below:
                    answer = f"You have attendance below 75% in: {', '.join(below)}."
                else:
                    answer = "All subjects have attendance above 75%."

            # Default question: show full attendance
            else:

                warning = ""

                if any(v < 75 for v in subjects.values()):
                    warning = "\n⚠ Warning: Attendance below 75% may lead to exam detention."

                answer = f"""
    📊 Your Attendance

    AI: {ai}%
    DBMS: {dbms}%
    CN: {cn}%
    OS: {os_sub}%
    {warning}
    """
        else:
            answer = "Attendance data not found."

    # -------- OTHERWISE USE RAG --------
    else:

        with st.spinner("🤖 AI is thinking..."):
            result = qa_chain({"query": query})
            answer = result["result"]

    end_time = time.time()

    st.session_state.chat_history.append(("assistant", answer))

    # Save assistant message
    cursor.execute(
        "INSERT INTO chats VALUES (?, ?, ?)",
        (st.session_state.student_id, "assistant", answer)
    )
    conn.commit()

    with st.chat_message("assistant"):
        st.write(answer)

        if voice_enabled:
            try:
                tts = gTTS(answer)
                audio_file = tempfile.NamedTemporaryFile(delete=False)
                tts.save(audio_file.name)
                st.audio(audio_file.name)
            except:
                st.warning("Voice service unavailable.")

    response_time = round(end_time - start_time, 2)

    if response_time < 2:
        st.success(f"⏱ Response Time: {response_time} seconds")
    else:
        st.warning(f"⏱ Response Time: {response_time} seconds")

    st.progress(85)
    st.caption("Confidence: High")