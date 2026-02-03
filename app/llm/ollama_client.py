from ollama import Client
import os
from dotenv import load_dotenv

load_dotenv()

class OllamaClient:
    def __init__(self):
        self.client = Client(
            host="https://ollama.com",
            headers={
            'Authorization': (
                'Bearer ' + os.getenv("OLLAMA_API_KEY")
                )
            },
        )
        self.model = "gpt-oss:120b"

    def generate_text(self, messages: list[dict]) -> str:
    
        return self.client.chat(model=self.model, messages=messages)

