from typing import Iterable
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


class Chunker():
    def __init__(self, chunkSize:int=150, chunkOverlap:int=15):
        self.text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunkSize,
        chunk_overlap=chunkOverlap
        )
        self.chunks: list[Document] | None = None

    def chunk_docs(self, docs:Iterable[Document]):
        self.chunks = self.text_splitter.split_documents(docs)
    
    def get_texts(self) -> list[str]:
        if not self.chunks:
            raise RuntimeError("No Chunks created")
        return [chunk.page_content for chunk in self.chunks]
    
    def get_metadatas(self) -> list[dict]:
        if not self.chunks:
            raise RuntimeError("No Chunks created")
        return [chunk.metadata for chunk in self.chunks]
    
