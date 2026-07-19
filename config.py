import os

from dotenv import load_dotenv
from openai import OpenAI
from langchain_openai import ChatOpenAI

load_dotenv(dotenv_path=".env")

openai_api_key = os.getenv("OPENAI_API_KEY")

client = OpenAI(api_key=openai_api_key)

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7
)