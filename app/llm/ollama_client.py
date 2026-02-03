from ollama import Client
import os

class OllamaClient:
    def __init__(self):
        self.client = Client(
            host="https://ollama.com",
            headers={
            'Authorization': (
                'Bearer 0e72efa278764b12a3143a758fd8f296.z7w1MGIgVijyqpmrcHD61dzB'
                )
            },
        )
        self.model = "gpt-oss:120b"

    def generate_text(self, messages: list[dict]) -> str:
    
        return self.client.chat(model=self.model, messages=messages)

