from rag_pipeline import RAGPipeline

DB_NAME="test"

rag = RAGPipeline(DB_NAME)


    


if __name__ == "__main__":
    # rag.ingest()
    # print(rag.query("What is Optimisation"))
    # print(rag.retrieval_qa("What does the text say"))
    # print(rag.retrieval_with_prompt_temp("is probability a class topic?"))
    while True:
        user_input = input("Enter query: ")
        if user_input in ["quit", "k", "cancel"]: break
        print(rag.retrieval_convo(user_input))

    
    # texts = [
    # """The Amanita phalloides has a large and imposing epigeous (aboveground) fruiting body (basidiocarp).""",
    # """A mushroom with a large fruiting body is the Amanita phalloides. Some varieties are all-white.""",
    # """A. phalloides, a.k.a Death Cap, is one of the most poisonous of all known mushrooms.""",
    # ]
    # smalldb = Chroma.from_texts(texts, embedding=sentence_embedding_langchain)
    # question = "Tell me about all-white mushrooms with large fruiting bodies"
    # print(smalldb.similarity_search(question, k=2))
    # print(smalldb.max_marginal_relevance_search(question, k=2, fetch_k=3))