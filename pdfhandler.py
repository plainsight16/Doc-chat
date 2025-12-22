from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path
from typing import Iterable
from langchain_core.documents import Document

class PdfHandler():
    def extract_docs(self, *pdf_paths:str) -> Iterable[Document]:
        docs:Iterable[Document] = []
        for pdf_path in pdf_paths:
            pdf_file = Path(pdf_path)

            if not pdf_file.exists():
                raise FileNotFoundError("No pdf found at this path")
            
            if not pdf_file.suffix.lower() == ".pdf":
                raise ValueError("File must be a pdf file")
            docs.extend(PyPDFLoader(pdf_file).load())
        return docs
