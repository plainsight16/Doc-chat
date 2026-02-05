from vector_db import VectorDB
from chunking import Chunker
from pdfhandler import PdfHandler
from query_router import router_chain
from llm import gemini_model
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

        self.vectordb.add_documents(doc_chunks)

    def ingest_custom(self, path:str):
        chunker = Chunker()
        doc = PdfHandler().extract_docs(path)
        chunks = chunker.chunk_docs(doc)
        self.vectordb.add_documents(chunks)

    def query(self, query:str) -> list[str]:
        return self.vectordb.similarity_search(query)
    
    def smart_query(self, query:str):
        decision = router_chain.invoke({"question": query})["text"].strip()

        if decision == "RAG":
            return self.retrieval_with_prompt_temp(query)
        else:
            content = gemini_model.invoke(query).content
            return content

    def retrieval_qa(self, query:str):
        return self.vectordb.retrieval_qa(query)
    
    def retrieval_with_prompt_temp(self,  query:str):
        return self.vectordb.retrieval_from_prompts(query)
    
    def retrieval_convo(self, query:str):
        return self.vectordb.convo(query)