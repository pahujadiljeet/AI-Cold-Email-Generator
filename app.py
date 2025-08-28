import os, json, time
import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, SystemMessage
from utils import build_prompt

# ---------- Env & defaults ----------
load_dotenv()
DEFAULT_CHROMA_DIR = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma")
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama3-70b-8192")

st.set_page_config(page_title="Cold Email Generator (Groq + Chroma + LangChain)", page_icon="✉️", layout="wide")

st.sidebar.title("⚙️ Settings")

groq_api_key = st.sidebar.text_input(
    "GROQ API Key",
    value=os.getenv("GROQ_API_KEY", ""),
    type="password",
    help="Get it from Groq Cloud. Save in .env to avoid pasting everytime."
)
model_name = st.sidebar.text_input("Model", value=DEFAULT_MODEL)

chroma_dir = st.sidebar.text_input("ChromaDB persist dir", value=DEFAULT_CHROMA_DIR)
top_k = st.sidebar.slider("Top-K portfolio matches", 1, 12, 6)
score_threshold = st.sidebar.slider("Match confidence threshold", 0.0, 1.0, 0.35, 0.05)

tone = st.sidebar.selectbox("Tone", ["Professional", "Warm", "Confident", "Humble", "Direct"], index=1)
length = st.sidebar.selectbox("Length", ["Default (≈200 words)", "Short (≤120 words)", "Long (≤280 words)"], index=0)
num_variations = st.sidebar.slider("Number of Email Variations", 1, 3, 1)

with st.sidebar.expander("Candidate Profile", expanded=True):
    name = st.text_input("Your Name", value="Rimsha Fatima")
    target_role = st.text_input("Target Role", value="Graphic Designer")
    contact = st.text_input("Contact (email/phone/portfolio)", value="rimsha@example.com | behance.net/rimsha")

candidate_profile = {"name": name, "target_role": target_role, "contact": contact}

st.title("✉️ AI Cold Email Generator")
st.caption("Groq (Llama) + LangChain + ChromaDB | Paste a job description, retrieve your best matching portfolio bullets, and generate a tailored cold email.")

# ---------- Input area ----------
job_desc = st.text_area("Job Description or role summary", height=220, placeholder="Paste the JD here...")

colA, colB = st.columns([3, 2])
with colB:
    st.markdown("**Index Utilities**")
    if st.button("Rebuild Index (from ./portfolio)", help="Runs ingestion on the portfolio folder and rebuilds Chroma"):
        with st.spinner("Building Chroma index ... this may take a minute"):
            import subprocess, sys
            cmd = [sys.executable, "ingest.py", "--input_dir", "./portfolio", "--chroma_dir", chroma_dir]
            try:
                out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
                st.success("Ingestion complete.")
                st.code(out)
            except subprocess.CalledProcessError as e:
                st.error("Ingestion failed. See logs:")
                st.code(e.output)

def safe_json_loads(txt: str):
    try:
        return json.loads(txt)
    except Exception:
        return None

# ---------- Retrieval with scoring & threshold ----------
def retrieve_snippets(query: str, k: int, threshold: float, chroma_dir: str):
    """
    Returns:
      snippets: list[str] (prefixed with [score=..] for preview use)
      scored: list[(Document, score)]
    """
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = Chroma(embedding_function=embeddings, persist_directory=chroma_dir)

    # higher score = better semantic match, in [0,1]
    results = vectordb.similarity_search_with_relevance_scores(query, k=k)
    filtered = [(doc, score) for doc, score in results if score >= threshold]

    snippets = []
    for doc, score in filtered:
        content = (doc.page_content or "").strip()
        snippets.append(f"[score={score:.2f}] " + content[:600])

    return snippets, filtered

# ---------- Main action ----------
if st.button("Generate Tailored Email", type="primary", disabled=(not job_desc or not groq_api_key)):
    if not groq_api_key:
        st.warning("Please provide your GROQ_API_KEY in the sidebar first.")
        st.stop()

    with st.spinner("Retrieving portfolio matches ..."):
        snippets, scored = retrieve_snippets(job_desc, k=top_k, threshold=score_threshold, chroma_dir=chroma_dir)

    st.subheader("Top Portfolio Matches")
    if scored:
        for i, (doc, score) in enumerate(scored, 1):
            with st.expander(f"Match #{i} — confidence {score:.2f}"):
                st.write((doc.page_content or "").strip())
    else:
        st.info("No high-confidence matches. Proceeding without portfolio evidence (generic email).")

    st.subheader("Generated Email")

    # increase temperature slightly for diversity when >1 variation
    temp = 0.4 if num_variations == 1 else 0.7
    try:
        llm = ChatGroq(api_key=groq_api_key, model_name=model_name, temperature=temp, max_tokens=700)
    except TypeError:
        # Compatibility with older versions that use 'model' instead of 'model_name'
        llm = ChatGroq(api_key=groq_api_key, model=model_name, temperature=temp, max_tokens=700)

    # build a list of tones to diversify variations
    palette = ["Professional", "Warm", "Confident", "Humble", "Direct"]
    tones_for_runs = [tone] + [t for t in palette if t != tone]
    tones_for_runs = tones_for_runs[:num_variations]

    def generate_one(chosen_tone: str):
        prompt_single = build_prompt(
            job_desc=job_desc,
            portfolio_snippets=snippets,   # will be [] if no high-confidence match
            candidate_profile=candidate_profile,
            tone=chosen_tone,
            length_hint=length,
        )
        chain_single = prompt_single | llm | StrOutputParser()
        raw = chain_single.invoke({})
        data = safe_json_loads(raw)
        return data, raw

    outputs = []
    with st.spinner(f"Generating {num_variations} variation(s) ..."):
        for i in range(num_variations):
            data, raw = generate_one(tones_for_runs[i])
            if not data:
                outputs.append({"subject": "(parse error)", "body": raw})
            else:
                subject = data.get("subject", "").strip() or "(no subject)"
                body = data.get("body", "").strip() or "(no body)"
                outputs.append({"subject": subject, "body": body})

    # ---- render variations + downloads
    combined_txt_parts = []
    for i, out in enumerate(outputs, 1):
        st.markdown(f"### Variation {i} — Tone: **{tones_for_runs[i-1]}**")
        st.markdown(f"**Subject:** {out['subject']}")
        st.text_area(f"Email Body {i}", out["body"], height=260, key=f"body_{i}")

        st.download_button(
            label=f"Download Variation {i} (.txt)",
            data=f"Subject: {out['subject']}\n\n{out['body']}",
            file_name=f"cold_email_var_{i}.txt",
            key=f"dl_{i}"
        )
        st.markdown("---")
        combined_txt_parts.append(f"Variation {i}\nSubject: {out['subject']}\n\n{out['body']}\n\n")

    st.download_button(
        label="Download All Variations (.txt)",
        data="".join(combined_txt_parts),
        file_name="cold_email_all.txt",
        key="dl_all"
    )

st.markdown("---")
with st.expander("FAQ / Tips"):
    st.markdown("""
- **Where do I put my portfolio?** Add `.txt`, `.md`, or `.pdf` files into the `./portfolio` folder and click **Rebuild Index**.
- **Which embeddings are used?** `sentence-transformers/all-MiniLM-L6-v2` (free HF model).
- **Which LLM is used?** Groq-hosted Llama. You can change the model name in the sidebar or `.env`.
- **Privacy?** Docs are embedded locally into Chroma on your machine. Only the prompt content is sent to Groq when generating the email.
""")
