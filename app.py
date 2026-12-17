import streamlit as st
import uuid
from rag_pipline import (
    process_uploaded_pdf,
    answer_question
)


st.set_page_config(
    page_title="Enter RAG Assistant",
    page_icon="📄",
    layout="wide"
)

st.title("Enterprise RAG Assistant")

st.write(
    "Upload your PDF documents and ask questions "
    "based on their content."
)
if "customer_id" not in st.session_state:
    st.session_state.customer_id = str(uuid.uuid4())

st.header("Upload Document")
uploaded_files = st.file_uploader(
    "choose PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("Process Documents"):
    if uploaded_files:
        for uploaded_file in uploaded_files:
            with st.spinner(f"Processing {uploaded_file.name}...."):
                stored_count = process_uploaded_pdf(
                    uploaded_file,   
                    st.session_state.customer_id,
                    uploaded_file.name
                )    

            st.success(
                f"{uploaded_file.name}: {stored_count} chunks stored succesfullly!"
            )                 



st.header("Ask questions")
question = st.text_input(
    "Enter your question"
)
if st.button("Ask"):
    if question:
        answer = answer_question(
            question,
            st.session_state.customer_id
        )

        st.write(answer)

        