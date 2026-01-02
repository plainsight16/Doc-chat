from vector_db import VectorDB
from chunking import Chunker
from pdfhandler import PdfHandler
from langchain_core.documents import Document
from typing import Iterable

class RAGPipeline:
    def __init__(self, dbname):
        self.vectordb = VectorDB(dbname)
    
    def ingest(self):
        chunker = Chunker()
        pdfs = []
        for i in range(1, 13):
            if i == 7:
                continue
            pdf_path = f"./docs/cs229/cs229-notes{i}.pdf"
            pdfs.append(pdf_path)

        pdfs.append("./docs/cs229/cs229-notes7a.pdf")
        pdfs.append("./docs/cs229/cs229-notes7b.pdf")
        pdfs.append("./docs/cs229/cs229-notes-dt.pdf")
        pdfs.append("./docs/cs229/cs229-notes-deep_learning.pdf")
        pdfs.append("./docs/cs229/cs229-error-analysis.pdf")

        docs:Iterable[Document] = PdfHandler().extract_docs(*pdfs)
        doc_chunks = chunker.chunk_docs(docs)

        self.vectordb._add_documents(doc_chunks)

    def query(self, query:str) -> list[str]:
        return self.vectordb.similarity_search(query)

    def retrieval_qa(self, query:str):
        return self.vectordb.retrieval_qa(query)
    
    def retrieval_with_prompt_temp(self,  query:str):
        return self.vectordb.retrieval_from_prompts(query)
    
    def retrieval_convo(self, query:str):
        return self.vectordb.convo(query)