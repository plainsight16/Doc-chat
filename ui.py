import streamlit as st
from rag_pipeline import RAGPipeline

DB_NAME="test"
@st.cache_resource
def load_rag():
    return RAGPipeline(DB_NAME)

rag = load_rag()

st.title("chat bot")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


if prompt := st.chat_input("What's up?"):
    with st.chat_message("user"):
        st.markdown(prompt)
    
    st.session_state.messages.append({"role": "user", "content": prompt})

    response = rag.smart_query(prompt)
    with st.chat_message("assistant"):
        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})


# File uploader widget
uploaded_file = st.file_uploader("Choose a file", type=["pdf"])

if uploaded_file:
    # Display details about the uploaded file
    st.write("Filename:", uploaded_file.name)
    st.write("File type:", uploaded_file.type)

    # Process the file based on its type
    file_type = uploaded_file.type
    if file_type == "application/pdf":
        st.success("PDF uploaded successfully.")
    else:
        st.error("Unsupported file type uploaded.")
    
    path = f"./docs/{uploaded_file.name}"
    with open(path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    rag.ingest_custom(path)