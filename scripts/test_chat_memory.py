
import requests
import json
from typing import List

# Configuration
API_URL = "http://localhost:8000/api/v1/rag/query"

def query_rag(query: str, history: List[dict] = []) -> str:
    """Send a query to the RAG endpoint."""
    payload = {
        "query": query,
        "history": history
    }
    
    try:
        response = requests.post(API_URL, json=payload)
        response.raise_for_status()
        return response.json()["answer"]
    except Exception as e:
        print(f"Error querying RAG: {e}")
        return ""

def main():
    print("Testing Chat Memory...")
    
    # 1. First Turn: Establish context
    query1 = "My name is Jed."
    print(f"\nTurn 1 Query: {query1}")
    answer1 = query_rag(query1)
    print(f"Turn 1 Answer: {answer1}")
    
    if not answer1:
        print("Failed to get answer for Turn 1.")
        return

    # 2. Second Turn: Ask based on context
    history = [
        {"role": "user", "content": query1},
        {"role": "assistant", "content": answer1}
    ]
    
    query2 = "What is my name?"
    print(f"\nTurn 2 Query: {query2}")
    answer2 = query_rag(query2, history)
    print(f"Turn 2 Answer: {answer2}")
    
    # Verification
    if "Jed" in answer2:
        print("\nSUCCESS: Chat memory verified. The model remembered the name.")
    else:
        print("\nFAILURE: Chat memory failed. The model did not recall the name.")

if __name__ == "__main__":
    main()
