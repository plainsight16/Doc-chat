from sentence_transformers import SentenceTransformer
from chromadb.api.types import EmbeddingFunction, Embeddings, Documents
# from google import genai
# from google.genai import types
# from google.api_core.exceptions import ResourceExhausted



class SentenceTransformerEmbeddingFunction(EmbeddingFunction):
    def __init__(self, model_name:str="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name, local_files_only=True)
    

    def __call__(self, input:Documents) -> Embeddings:
        return self.model.encode(
            input,
            show_progress_bar=False,
            convert_to_numpy=True
        ).tolist()

    @staticmethod
    def name() -> str:
        return "sentence-transformers"
    

# class GeminiEmbeddingFunction:
#     def __init__(
#         self,
#         model: str = "text-embedding-004",
#         task_type: str = "RETRIEVAL_DOCUMENT",
#     ):
#         self.model = model
#         self.task_type = task_type
#         self.client = genai.Client()

#     def __call__(self, documents) -> list[list[float] | None]:
#         response = self.client.models.embed_content(
#             model=self.model,
#             contents=documents,
#             config=types.EmbedContentConfig(
#                 task_type=self.task_type
#             ),
#         )
#         if not response:
#             return [None]

#         # Extract raw vectors for Chroma
#         return [e.values for e in response.embeddings]  # type: ignore

#     def name(self) -> str:
#         return f"gemini::{self.model}::{self.task_type}"

#     # 🔑 RECOMMENDED (prevents false conflicts)
#     def __eq__(self, other) -> bool:
#         return (
#             isinstance(other, GeminiEmbeddingFunction)
#             and self.model == other.model
#             and self.task_type == other.task_type
#         )