from vector_db import createVectorDb
from embedding import SentenceTransformerEmbeddingFunction
from chunking import Chunker
from pdfhandler import PdfHandler
from langchain_core.documents import Document
from typing import Iterable

sentence_embeddingfn = SentenceTransformerEmbeddingFunction()
vectordb = createVectorDb("test", embeddingfn=sentence_embeddingfn)

chunker = Chunker()
docs:Iterable[Document] = PdfHandler().extract_docs("test-Andrew_NG.pdf", "test.pdf")
chunker.chunk_docs(docs)

texts: list[str] = chunker.get_texts()
metadatas = chunker.get_metadatas()
vectordb._add_documents(texts, metadatas)


if __name__ == "__main__":
    print(vectordb.query(["what is an optimiser"]))
