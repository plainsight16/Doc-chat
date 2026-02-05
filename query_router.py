from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import LLMChain
from llm import gemini_model

ROUTER_PROMPT = PromptTemplate.from_template("""
You are a classifier.

Decide if the user's question REQUIRES information from a document database.

Answer ONLY "RAG" or "CHAT".

Question: {question}
""")

router_chain = LLMChain(llm=gemini_model, prompt=ROUTER_PROMPT)
