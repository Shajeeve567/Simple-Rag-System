from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
import os

load_dotenv()
openrouter_api = os.getenv("OPENAI_API_KEY")



class LLM:
    def __init__(self, model_name : str):
        self.model_name = model_name

    def set_model(self):
        try:
            llm = ChatOpenAI(
                # model="meta-llama/llama-3.1-8b-instruct",
                model=self.model_name,
                temperature=0,
                max_retries=2,
                base_url="https://openrouter.ai/api/v1",
                api_key=openrouter_api
            )
            return llm
        except Exception as e:
            print(f"An unexpected error occurred: {e}")

    def talk_with_llm(self):
        return self.set_model()

