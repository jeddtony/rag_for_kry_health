import os
from typing import List, Optional
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.documents import Document

load_dotenv()

# Constants
PERSIST_DIRECTORY = "chroma_db"

class KryRetriever:
    def __init__(self, persist_dir: str = PERSIST_DIRECTORY, k: int = 4):
        """
        Initialize the KryRetriever.
        
        Args:
            persist_dir: Path to the ChromaDB persistence directory.
            k: Number of documents to retrieve.
        """
        self.k = k
        self.persist_dir = persist_dir
        
        # Initialize Embeddings
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is not set")
            
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        
        # Initialize Vector Store
        if not os.path.exists(persist_dir):
            raise FileNotFoundError(f"ChromaDB not found at {persist_dir}. Please run vectorization first.")
            
        self.vector_store = Chroma(
            persist_directory=persist_dir,
            embedding_function=self.embeddings
        )
        
        # Initialize LLM
        # Using gpt-4.1-nano as requested by user. 
        # Note: If this model name is invalid, it will fail at runtime.
        self.llm = ChatOpenAI(model="gpt-4.1-nano", temperature=0)

    def retrieve_documents(self, query: str) -> List[Document]:
        """Retrieve relevant documents for a query."""
        # Using similarity search
        docs = self.vector_store.similarity_search(query, k=self.k)
        return docs

    def query(self, user_query: str, history: List[dict] = []) -> str:
        """
        Full RAG pipeline: Retrieve docs -> Generate Answer.
        Always returns answers in Swedish.
        """
        # 1. Retrieve
        docs = self.retrieve_documents(user_query)
        
        # 2. Format Context
        context_parts = []
        for i, doc in enumerate(docs):
            source = os.path.basename(doc.metadata.get('source', 'Unknown'))
            context_parts.append(f"Source: {source}\nContent:\n{doc.page_content}")
            
        context_str = "\n\n---\n\n".join(context_parts) if context_parts else None
        
        # 3. Generate Answer in Swedish
        system_prompt = (
            "You are a helpful assistant for Kry/Livi. "
            "Use the provided context and conversation history to answer the user's question. "
            "IMPORTANT: Always respond in Swedish (svenska). "
            "If the answer cannot be found in the context or history, politely say you don't know in Swedish. "
            "Keep the answer concise and helpful."
        )
        
        if context_str:
            user_message = (
                f"Context:\n{context_str}\n\n"
                f"Question: {user_query}"
            )
        else:
            user_message = (
                f"Jag kunde inte hitta någon relevant information i kunskapsbasen för att besvara din fråga. "
                f"Svara artigt på svenska och låt användaren veta att du inte kunde hitta relevant information.\n\n"
                f"Question: {user_query}"
            )
        
        messages = [SystemMessage(content=system_prompt)]
        
        # Add history
        for msg in history:
            if msg.role == "user":
                messages.append(HumanMessage(content=msg.content))
            elif msg.role == "assistant":
                from langchain_core.messages import AIMessage
                messages.append(AIMessage(content=msg.content))
        
        messages.append(HumanMessage(content=user_message))
        
        response = self.llm.invoke(messages)
        return response.content

if __name__ == "__main__":
    # Simple test
    try:
        retriever = KryRetriever()
        print("Retriever initialized successfully.")
        
        test_query = "Hur hanterar jag stress?"
        print(f"\nTesting query: {test_query}")
        answer = retriever.query(test_query)
        print("\nAnswer:")
        print(answer)
        
    except Exception as e:
        print(f"Error: {e}")
