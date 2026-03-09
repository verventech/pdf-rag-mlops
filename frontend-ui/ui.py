import streamlit as st
import requests

BACKEND_URL = "http://verventech-backend:8000"

st.set_page_config(page_title="Verventech AI", layout="wide")
st.title("🚀 Newer Verventech Academy RAG")

# Sidebar for Uploads
with st.sidebar:
    st.header("Admin: Upload PDF")
    pdf_file = st.file_uploader("Choose a PDF", type="pdf")
    if st.button("Process Document"):
        if pdf_file:
            files = {"file": (pdf_file.name, pdf_file.getvalue(), "application/pdf")}
            res = requests.post(f"{BACKEND_URL}/upload-pdf/", files=files)
            st.success("File Indexed!")

# Main Chat Area
st.header("Hey, Chat with your PDF")
query = st.text_input("Ask a question about the courses...")

if st.button("Ask AI"):
    if query:
        res = requests.get(f"{BACKEND_URL}/chat/", params={"question": query})
        if res.status_code == 200:
            data = res.json()
            st.markdown(f"### Answer:\n{data['answer']}")
            with st.expander("Show Sources"):
                for c in data['context']:
                    st.write(f"- {c}")