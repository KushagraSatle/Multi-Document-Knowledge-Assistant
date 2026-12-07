import streamlit as st
import os

from ingestion import (
    load_multiple_documents,
    Document_splitting,
    embed_and_store
)

from retrive import (
    doc_retrival,
    generate_response
)


# --------------------------------
# Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Multi-Document Knowledge Assistant",
    page_icon="📚",
    layout="wide"
)


# --------------------------------
# Session State
# --------------------------------

if "documents_processed" not in st.session_state:
    st.session_state.documents_processed = False

if "question" not in st.session_state:
    st.session_state.question = ""

if "answer" not in st.session_state:
    st.session_state.answer = ""


# --------------------------------
# Clear Function
# --------------------------------

def clear_chat():
    st.session_state.question = ""
    st.session_state.answer = ""


# --------------------------------
# Custom UI
# --------------------------------

st.title("📚 Multi-Document Knowledge Assistant")

st.markdown(
    """
    Upload your documents and ask questions.
    Get accurate answers using AI-powered RAG.
    """
)

st.divider()


# --------------------------------
# Document Upload Section
# --------------------------------

st.subheader("📁 Upload Documents")

uploaded_files = st.file_uploader(
    "Upload your documents",
    type=["pdf", "docx", "txt", "csv"],
    accept_multiple_files=True
)


# --------------------------------
# Process Documents
# --------------------------------

if st.button("Process Documents", type="primary"):

    if not uploaded_files:

        st.warning("Please upload at least one document.")

    else:

        try:

            os.makedirs("uploaded_data", exist_ok=True)

            file_paths = []

            with st.spinner("Processing your documents..."):

                for file in uploaded_files:

                    file_path = os.path.join(
                        "uploaded_data",
                        file.name
                    )

                    with open(file_path, "wb") as f:
                        f.write(file.getbuffer())

                    file_paths.append(file_path)

                documents = load_multiple_documents(file_paths)

                chunks = Document_splitting(documents)

                vector_db = embed_and_store(chunks)

                st.session_state.documents_processed = True

            st.success("Documents processed successfully!")

            st.write(f"Total documents loaded: {len(documents)}")

            st.write(f"Total chunks created: {len(chunks)}")

            st.write("Documents stored successfully in ChromaDB.")

        except Exception as e:

            st.error(f"Error processing documents: {e}")


st.divider()


# --------------------------------
# Question Answering Section
# --------------------------------

st.subheader("💬 Ask Questions")

if st.session_state.documents_processed:

    question = st.text_input(
        "Enter your question:",
        placeholder="Ask something about your documents...",
        key="question"
    )

    col1, col2 = st.columns([1, 1])

    with col1:

        ask_button = st.button(
            "Generate Answer",
            type="primary"
        )

    with col2:

        st.button(
            "Clear",
            on_click=clear_chat
        )

    # Generate Answer

    if ask_button:

        if question.strip():

            try:

                with st.spinner("Searching documents and generating answer..."):

                    docs = doc_retrival(question)

                    response = generate_response(
                        docs,
                        question
                    )

                    st.session_state.answer = response

            except Exception as e:

                st.error(f"Error generating response: {e}")

        else:

            st.warning("Please enter a question.")

    # Display AI Response

    if st.session_state.answer:

        st.markdown("### 🤖 AI Response")

        st.write(st.session_state.answer)

else:

    st.info("Please upload and process documents before asking questions.")


# --------------------------------
# Footer
# --------------------------------

st.divider()

st.caption(
    "Powered by LangChain | ChromaDB | NVIDIA Embeddings | LLMs"
)