from vector_db import VectorDB


class Retriever:
    def __init__(self, vectordb:VectorDB):
        self.vectordb = vectordb
    
    def retrieve(self, query:str, n:int=4) -> list[str]:
        return self.vectordb.similarity_search(query,  n)
    

