import os
import fitz
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

# =====================================
# LOAD ENV
# =====================================

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# =====================================
# STREAMLIT PAGE
# =====================================

st.set_page_config(
    page_title="PDF Course Summarizer",
    layout="wide"
)

st.title("📘 AI PDF Course Summarizer")
st.write("Upload lecture notes, books, or course PDFs and generate smart summaries.")

# =====================================
# PDF TEXT EXTRACTION
# =====================================


def extract_text_from_pdf(pdf_file):
    text = ""

    pdf = fitz.open(stream=pdf_file.read(), filetype="pdf")

    for page in pdf:
        text += page.get_text()

    return text

# =====================================
# TEXT CHUNKING
# =====================================


def split_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=4000,
        chunk_overlap=300
    )

    chunks = splitter.split_text(text)
    return chunks

# =====================================
# AI SUMMARIZATION
# =====================================


def summarize_chunk(chunk, summary_style):

    prompts = {
        "Short Summary": f"""
        Summarize these course notes clearly and concisely.
        Focus only on the most important ideas.

        Text:
        {chunk}
        """,

        "Detailed Notes": f"""
        Turn these notes into detailed study material.

        Include:
        - headings
        - explanations
        - important definitions
        - examples
        - formulas if present

        Text:
        {chunk}
        """,

        "Bullet Points": f"""
        Convert this into bullet-point revision notes.

        Text:
        {chunk}
        """,

        "Flashcards": f"""
        Create study flashcards from this content.

        Format:
        Q: question
        A: answer

        Text:
        {chunk}
        """,

        "Quiz": f"""
        Create quiz questions and answers from this study material.

        Include:
        - multiple choice
        - short answer
        - conceptual questions

        Text:
        {chunk}
        """
    }

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {
                "role": "system",
                "content": "You are an expert academic assistant that summarizes study material clearly."
            },
            {
                "role": "user",
                "content": prompts[summary_style]
            }
        ],
        temperature=0.3
    )

    return response.choices[0].message.content

# =====================================
# FULL DOCUMENT PIPELINE
# =====================================


def summarize_document(text, summary_style):

    chunks = split_text(text)

    summaries = []

    progress_bar = st.progress(0)

    for i, chunk in enumerate(chunks):

        summary = summarize_chunk(chunk, summary_style)
        summaries.append(summary)

        progress = (i + 1) / len(chunks)
        progress_bar.progress(progress)

    combined_summary = "\n\n".join(summaries)

    # Final refinement pass
    final_prompt = f"""
    Combine and refine these summaries into one clean final study document.

    Make it organized and easy to study.

    Content:
    {combined_summary}
    """

    final_response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {
                "role": "system",
                "content": "You create high quality study summaries."
            },
            {
                "role": "user",
                "content": final_prompt
            }
        ],
        temperature=0.2
    )

    return final_response.choices[0].message.content

# =====================================
# UI
# =====================================

uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

summary_style = st.selectbox(
    "Choose summary type",
    [
        "Short Summary",
        "Detailed Notes",
        "Bullet Points",
        "Flashcards",
        "Quiz"
    ]
)

if uploaded_file:

    st.success("PDF uploaded successfully")

    with st.spinner("Extracting text from PDF..."):
        extracted_text = extract_text_from_pdf(uploaded_file)

    st.write(f"Document length: {len(extracted_text):,} characters")

    if st.button("Generate AI Summary"):

        with st.spinner("Generating summary..."):
            final_summary = summarize_document(
                extracted_text,
                summary_style
            )

        st.subheader("Generated Output")
        st.write(final_summary)

        # Save output
        os.makedirs("outputs", exist_ok=True)

        output_path = "outputs/summary.txt"

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(final_summary)

        st.download_button(
            label="Download Summary",
            data=final_summary,
            file_name="summary.txt",
            mime="text/plain"
        )
