from langchain_google_genai import ChatGoogleGenerativeAI

from dotenv import load_dotenv, find_dotenv

_ = load_dotenv(find_dotenv())

gemini_model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2
)