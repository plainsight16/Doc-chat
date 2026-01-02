import chromadb
from langchain_embedding import SentenceTransformerEmbeddings
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_community.document_compressors import FlashrankRerank
from langchain_classic.chains import RetrievalQA, ConversationalRetrievalChain
from langchain_core.prompts import PromptTemplate
from langchain_classic.memory import ConversationBufferMemory

from llm import gemini_model


class VectorDB():
    def __init__(self, collection_name:str, path:str="./chromadb"):
        self.chroma_client = chromadb.PersistentClient(path) 
        self.collection = Chroma(
            collection_name=collection_name,
            embedding_function=SentenceTransformerEmbeddings(),
            persist_directory=path
        )
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
    
    def _add_documents(self, docs:list[Document]):
        self.collection.add_documents(docs)
    
    def similarity_search(self, query_stmt:str, n_result:int=2) -> list[str]:
        result:list[Document] = self.collection.similarity_search(query_stmt, n_result)
        if result:
            return_str = [doc.page_content for doc in result]
            return return_str
        return []
    
    def retrieval_qa(self, query:str):
        qa_chain = RetrievalQA.from_chain_type(
                llm=gemini_model,
                retriever=self.collection.as_retriever(),
                return_source_documents=True
            )
        result = qa_chain.invoke({"query":query})
        return result["result"]
        # compressor = FlashrankRerank()
    
    def retrieval_from_prompts(self, query:str):
        template = '''Use the following context to answer the question at the end.
          If you don't know the answer just say you don't know, don't try to make up an answer.
          Use three sentences maximum. Keep the answer as concise as possible.
          {context}
          Question: {question}
          Helpful Answer:
          '''
        QA_CHAIN_PROMPT = PromptTemplate.from_template(template)
        qa_chain = RetrievalQA.from_chain_type(
            llm=gemini_model,
            retriever=self.collection.as_retriever(),
            return_source_documents=True,
            chain_type = "refine",
            # chain_type_kwargs={"prompt": QA_CHAIN_PROMPT}
        )
        result = qa_chain.invoke({"query": query})
        # return result["source_documents"][0]
        return result["result"]
    
    def convo(self, query:str):
        
        qa_chain = ConversationalRetrievalChain.from_llm(
            llm = gemini_model,
            retriever = self.collection.as_retriever(),
            memory=self.memory
        )
        result = qa_chain.invoke({"question": query})
        return result["answer"]
        








#    from google import genai
# from google.genai import types
# import time

# client = genai.Client()


# SYSTEM_PROMPT = """
# You are StoryBot, an automated service to generated short-stories from user's prompts.
# You first greet the user, then collect the prompt,
# the prompt would be in this format "genre -> characters".
# Summarise in this format genre -> [character1, character2, ...] 
# and then ask the user if there's anything else.
# Make sure to clarify if there are any main characters or specific characters for the story.
# Give the user a chance to respond before proceeding
# Only the story should be written in Shakespeare style.
# You should respond normally
# Only respond to prompts that are related to making a story, any other questions should be declined politely
# """

# chat = client.chats.create(
#     model="gemini-2.5-flash",
#     config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
# )

# def query(message, retries=5) -> str | None:
#     delay = 1
#     for _ in range(retries):
#         try:
#             response = chat.send_message(message)
#             return response.text

#         except Exception as e:
#             error_msg = str(e)

#             if "429" in error_msg or "rate" in error_msg.lower():
#                 time.sleep(delay)
#                 delay *= 2
#                 continue

#             if "503" in error_msg or "overloaded" in error_msg.lower():
#                 time.sleep(delay)
#                 delay *= 2
#                 continue

#             if "401" in error_msg or "permission" in error_msg.lower() or "key" in error_msg.lower():
#                 return "Error: Invalid or missing API key."

#             return f"Unexpected error: {error_msg}"
        
# def main():
#     print("""Hi, I am StoryBot.
# Tell me the kind of story you want and who should be in it.
# Use this format so I can understand you clearly:

# <Genre> -> <Character 1, Character 2, Character 3, ...>""")
#     while True:
#         user_input = input("Prompt: ")

#         if not user_input:
#             continue

#         if user_input == ":quit":
#             break

#         response = query(user_input)

#         print(f"Storybot: {response}")


# if __name__ == "__main__":
#     main()