import chromadb
import chromadb.utils.embedding_functions as embedding_functions
from chromadb.api.types import EmbeddingFunction, QueryResult
from dotenv import load_dotenv, find_dotenv
import os

_ = load_dotenv(find_dotenv())


class VectorDB():
    huggingface_ef = embedding_functions.HuggingFaceEmbeddingFunction(
        api_key=os.getenv("HF_TOKEN"),
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    def __init__(self, collection_name:str, path:str, embeddingfn:EmbeddingFunction | None):
        self.chroma_client = chromadb.PersistentClient(path)
        if embeddingfn:
            self.collection = self.chroma_client.get_or_create_collection(
                name=collection_name, 
                embedding_function=embeddingfn
            )
        else:
            self.collection = self.chroma_client.get_or_create_collection(
                name=collection_name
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


def createVectorDb(collection_name:str="my_collection", path:str="./chromadb", embeddingfn:EmbeddingFunction| None=None) -> VectorDB: 
    vectordb = VectorDB(collection_name, path, embeddingfn)
    return vectordb