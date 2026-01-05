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

    response = rag.retrieval_convo(prompt)
    with st.chat_message("assistant"):
        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})

