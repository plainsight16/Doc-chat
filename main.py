from vector_db import createVectorDb
from embedding import SentenceTransformerEmbeddingFunction
# from langchain_embedding import SentenceTransformerEmbeddings
from chunking import Chunker
from pdfhandler import PdfHandler
from langchain_core.documents import Document
from typing import Iterable
from langchain_chroma import Chroma

sentence_embeddingfn = SentenceTransformerEmbeddingFunction()
# sentence_embedding_langchain = SentenceTransformerEmbeddings()
vectordb = createVectorDb("test", embeddingfn=sentence_embeddingfn)

chunker = Chunker()
docs:Iterable[Document] = PdfHandler().extract_docs("test-Andrew_NG.pdf", "test.pdf")
chunker.chunk_docs(docs)

texts: list[str] = chunker.get_texts()
metadatas = chunker.get_metadatas()
vectordb._add_documents(texts, metadatas)


if __name__ == "__main__":
    print(vectordb.query(["what is an optimiser"]))
    
    # texts = [
    # """The Amanita phalloides has a large and imposing epigeous (aboveground) fruiting body (basidiocarp).""",
    # """A mushroom with a large fruiting body is the Amanita phalloides. Some varieties are all-white.""",
    # """A. phalloides, a.k.a Death Cap, is one of the most poisonous of all known mushrooms.""",
    # ]
    # smalldb = Chroma.from_texts(texts, embedding=sentence_embedding_langchain)
    # question = "Tell me about all-white mushrooms with large fruiting bodies"
    # print(smalldb.similarity_search(question, k=2))
    # print(smalldb.max_marginal_relevance_search(question, k=2, fetch_k=3))