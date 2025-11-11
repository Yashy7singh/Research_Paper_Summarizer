import streamlit as st
from downloader import fetch_paper
from parser import extract_text_from_pdf
from summarizer_agent import create_agent

st.set_page_config(page_title="Paper Summarizer", layout="wide")

st.title("📄 Research Paper Summarizer")
query = st.text_input("Enter a research paper topic:")

uploaded_file = st.file_uploader("Or upload a PDF file:", type="pdf")


if st.button("Summarize"):
    agent = create_agent()

    if uploaded_file:
        with open("temp.pdf", "wb") as f:
            f.write(uploaded_file.read())
        summary  = agent.invoke({"pdf_path":"temp.pdf"})

    elif query:
        papers = fetch_paper(query)
        st.write(f"Found paper: {papers[0]['title']}")
        summary = agent.invoke({"query":query})
    
    else:
        st.warning("⚠️ Please upload a PDF or enter a query.")
        summary = None

    
    if summary:
        st.subheader("Summary:")
        st.write(summary)
