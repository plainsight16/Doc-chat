import chromadb
from langchain_embedding import SentenceTransformerEmbeddings
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_community.document_compressors import FlashrankRerank
from langchain_classic.chains import RetrievalQA, ConversationalRetrievalChain
from langchain_core.prompts import PromptTemplate
from langchain_classic.memory import ConversationBufferMemory

from llm import gemini_model

class VectorDB():
    def __init__(self, collection_name:str, path:str="./chromadb"):
        self.chroma_client = chromadb.PersistentClient(path) 
        self.collection = Chroma(
            collection_name=collection_name,
            embedding_function=SentenceTransformerEmbeddings(),
            persist_directory=path
        )
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
        )
    
    def add_documents(self, docs:list[Document]):
        self.collection.add_documents(docs)
    
    def similarity_search(self, query_stmt:str, n_result:int=2) -> list[str]:
        result:list[Document] = self.collection.similarity_search(query_stmt, n_result)
        if result:
            return_str = [doc.page_content for doc in result]
            return return_str
        return []
    
    def retrieval_qa(self, query:str):
        qa_chain = RetrievalQA.from_chain_type(
                llm=gemini_model,
                retriever=self.collection.as_retriever(),
                return_source_documents=True
            )
        result = qa_chain.invoke({"query":query})
        return result["result"]
        # compressor = FlashrankRerank()
    
    def retrieval_from_prompts(self, query:str):
        template = """
                    You are a question answering system.

                    You MUST answer ONLY using the information provided in the context.
                    If the answer cannot be found in the context, say:
                    "I don't know based on the provided documents."

                    DO NOT use prior knowledge.
                    DO NOT guess.
                    DO NOT explain concepts not explicitly in the context.

                    Context:
                    {context}

                    Question: {question}

                    Answer:
                """
        QA_CHAIN_PROMPT = PromptTemplate.from_template(template)
        qa_chain = RetrievalQA.from_chain_type(
            llm=gemini_model,
            retriever=self.collection.as_retriever(),
            return_source_documents=True,
            chain_type = "refine",
            chain_type_kwargs={"prompt": QA_CHAIN_PROMPT}
        )
        result = qa_chain.invoke({"query": query})
        # return result["source_documents"][0]
        return result["result"]
    
    def convo(self, query:str):
        qa_chain = ConversationalRetrievalChain.from_llm(
            llm = gemini_model,
            retriever = self.collection.as_retriever(search_kwargs={"k": 3}),
            memory=self.memory,
        )
        try:
            result = qa_chain.invoke({"question": query})
        except Exception as _:
            return "Model is overloaded, Try Again"
        return result["answer"]