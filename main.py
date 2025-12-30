from vector_db import VectorDB
from chunking import Chunker
from pdfhandler import PdfHandler
from langchain_core.documents import Document
from typing import Iterable
from rag_pipeline import RAGPipeline

DB_NAME="test"

def ingest():
    vectordb = VectorDB(DB_NAME)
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

    vectordb._add_documents(doc_chunks)

def query(text:str):
    vectordb = VectorDB(DB_NAME)
    rag = RAGPipeline(vectordb)
    print(rag.retrieve_context(text))



    


if __name__ == "__main__":
    # ingest()
    query("What is Optimisation")

    
    # texts = [
    # """The Amanita phalloides has a large and imposing epigeous (aboveground) fruiting body (basidiocarp).""",
    # """A mushroom with a large fruiting body is the Amanita phalloides. Some varieties are all-white.""",
    # """A. phalloides, a.k.a Death Cap, is one of the most poisonous of all known mushrooms.""",
    # ]
    # smalldb = Chroma.from_texts(texts, embedding=sentence_embedding_langchain)
    # question = "Tell me about all-white mushrooms with large fruiting bodies"
    # print(smalldb.similarity_search(question, k=2))
    # print(smalldb.max_marginal_relevance_search(question, k=2, fetch_k=3))