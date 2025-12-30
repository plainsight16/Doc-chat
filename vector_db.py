import chromadb
from chromadb.api.types import QueryResult
from langchain_embedding import SentenceTransformerEmbeddings
from langchain_core.documents import Document
from langchain_chroma import Chroma


class VectorDB():
    def __init__(self, collection_name:str, path:str="./chromadb"):
        self.chroma_client = chromadb.PersistentClient(path) 
        self.collection = Chroma(
            collection_name=collection_name,
            embedding_function=SentenceTransformerEmbeddings(),
            persist_directory=path
        )
    
    def _add_documents(self, docs:list[Document]):
        self.collection.add_documents(docs)
    
    def similarity_search(self, query_stmt:str, n_result:int=2) -> list[str]:
        result:list[Document] = self.collection.similarity_search(query_stmt, n_result)
        if result:
            return_str = [doc.page_content for doc in result]
            return return_str
        return []