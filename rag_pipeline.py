from retriever import Retriever
from vector_db import VectorDB

class RAGPipeline:
    def __init__(self, vectordb:VectorDB):
        self.vectordb = vectordb
    def retrieve_context(self, query:str) -> list[str]:
        retriever = Retriever(self.vectordb)
        return retriever.retrieve(query)
