import chromadb
import chromadb.utils.embedding_functions as embedding_functions
from chromadb.api.types import EmbeddingFunction, QueryResult
from embedding import SentenceTransformerEmbeddingFunction
from dotenv import load_dotenv, find_dotenv
import os

_ = load_dotenv(find_dotenv())


class VectorDB():
    def __init__(self, collection_name:str, path:str):
        self.chroma_client = chromadb.PersistentClient(path)
        self.embeddingfn = SentenceTransformerEmbeddingFunction() 
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name, 
            embedding_function=self.embeddingfn
        )
    
    def _add_documents(self, docs:list[str], metadatas=None):
        self.collection.add(
            ids=[str(i) for i in range(len(docs))],
            metadatas=metadatas,
            documents=docs
        )
    
    def query(self, query_stmt:list[str], n_result:int=2) -> list[str]:
        results:QueryResult = self.collection.query(
            query_texts=query_stmt,
            n_results=n_result
        )
        if results and results['documents']:
            return results['documents'][0]
        return []