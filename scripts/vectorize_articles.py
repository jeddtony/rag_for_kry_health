import os
import glob
import argparse
import numpy as np
import plotly.graph_objects as go
from typing import List
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from tqdm import tqdm

# Try to load .env
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Define directories
DEFAULT_SOURCE_DIR = "kry_articles_markdown"
PERSIST_DIRECTORY = "chroma_db"
PLOT_FILENAME = "vector_visualization_3d.html"

def load_documents(source_dir: str) -> List:
    """Load all markdown files from the source directory."""
    files = glob.glob(os.path.join(source_dir, "*.md"))
    documents = []
    print(f"Found {len(files)} markdown files in {source_dir}")
    
    for file_path in tqdm(files, desc="Loading files"):
        try:
            loader = TextLoader(file_path, encoding='utf-8')
            documents.extend(loader.load())
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
    
    return documents

def split_documents(documents: List) -> List:
    """Split documents into chunks using tiktoken."""
    # Use from_tiktoken_encoder to respect token limits
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        model_name="gpt-4o",
        chunk_size=1000,
        chunk_overlap=100,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks")
    return chunks

def get_embeddings_service():
    """Initialize OpenAI embeddings."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("WARNING: OPENAI_API_KEY not found in environment variables.")
    return OpenAIEmbeddings(model="text-embedding-3-small")

def store_vectors(chunks: List, embeddings):
    """Store chunks in ChromaDB."""
    print("Creating/Updating Vector Store...")
    # Initialize Chroma with persistence
    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIRECTORY
    )
    print(f"Saved vectors to {PERSIST_DIRECTORY}")
    return db

def visualize_vectors(db, output_file: str):
    """Visualize vectors using PCA and t-SNE in 3D."""
    print("Fetching embeddings for visualization...")
    
    # Workaround: Fetch all data
    data = db.get(include=['embeddings', 'metadatas', 'documents'])
    embeddings_list = data['embeddings']
    metadatas = data['metadatas']
    documents = data['documents']
    
    if embeddings_list is None or len(embeddings_list) == 0:
        print("No embeddings found to visualize.")
        return

    # Convert to numpy array
    matrix = np.array(embeddings_list)
    print(f"Embedding matrix shape: {matrix.shape}")

    # Reduce dimensions
    n_samples = matrix.shape[0]
    n_components = min(50, n_samples)
    
    print("Running PCA...")
    pca = PCA(n_components=n_components)
    pca_result = pca.fit_transform(matrix)
    
    print("Running t-SNE (3D)...")
    perplexity = min(30, n_samples - 1) if n_samples > 1 else 1
    # 3 components for 3D
    tsne = TSNE(n_components=3, verbose=1, perplexity=perplexity, random_state=42)
    tsne_results = tsne.fit_transform(pca_result)

    # Prepare hover text
    hover_texts = []
    for i, meta in enumerate(metadatas):
        source = meta.get('source', 'Unknown')
        doc_content = documents[i] if documents[i] else ""
        content_preview = doc_content[:100] + "..."
        hover_texts.append(f"Source: {os.path.basename(source)}<br>Preview: {content_preview}")

    # Plot using Plotly
    fig = go.Figure(data=[go.Scatter3d(
        x=tsne_results[:, 0],
        y=tsne_results[:, 1],
        z=tsne_results[:, 2],
        mode='markers',
        marker=dict(
            size=5,
            color=tsne_results[:, 2],                # set color to an array/list of desired values
            colorscale='Viridis',   # choose a colorscale
            opacity=0.8
        ),
        text=hover_texts,
        hoverinfo='text'
    )])

    fig.update_layout(
        title='3D t-SNE visualization of Article Embeddings (OpenAI)',
        margin=dict(l=0, r=0, b=0, t=0),
        scene=dict(
            xaxis_title='t-SNE-1',
            yaxis_title='t-SNE-2',
            zaxis_title='t-SNE-3'
        )
    )
    
    fig.write_html(output_file)
    print(f"Visualization saved to {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Vectorize and visualize markdown articles.")
    parser.add_argument("--source", type=str, default=DEFAULT_SOURCE_DIR, help="Source directory for markdown files")
    parser.add_argument("--force", action="store_true", help="Force rebuild of vector store")
    args = parser.parse_args()

    if not os.path.exists(args.source):
        print(f"Directory {args.source} does not exist.")
        if args.source == DEFAULT_SOURCE_DIR and os.path.exists("kry_articles_english_markdown"):
             print("Consider using 'kry_articles_english_markdown' if intended.")
        return

    # 1. Load
    docs = load_documents(args.source)
    if not docs:
        print("No documents found.")
        return

    # 2. Split
    chunks = split_documents(docs)

    # 3. Embed & Store
    embeddings = get_embeddings_service()
    
    if os.path.exists(PERSIST_DIRECTORY) and not args.force:
        print(f"Loading existing ChromaDB from {PERSIST_DIRECTORY}...")
        db = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embeddings)
        
        existing_data = db.get()
        if existing_data and existing_data['ids'] and len(existing_data['ids']) > 0:
            print(f"Vector store already has {len(existing_data['ids'])} documents. Skipping addition. Use --force to rebuild.")
        else:
            print("Adding documents...")
            db.add_documents(chunks)
    else:
        if args.force and os.path.exists(PERSIST_DIRECTORY):
            import shutil
            print(f"Removing existing {PERSIST_DIRECTORY}...")
            shutil.rmtree(PERSIST_DIRECTORY)

        db = store_vectors(chunks, embeddings)

    # 4. Visualize
    visualize_vectors(db, PLOT_FILENAME)

if __name__ == "__main__":
    main()
