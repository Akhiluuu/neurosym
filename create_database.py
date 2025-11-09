import os
import shutil
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings

# --- 1. Configuration ---
KNOWLEDGE_BASE_DIR = "./knowledge_base"
PERSIST_DIR = "./chroma_db"
EMBEDDING_MODEL = "mxbai-embed-large"

def main():
    # --- 2. Load Knowledge Snippets ---
    print("Loading knowledge snippets...")

    # Check if knowledge_base directory exists
    if not os.path.exists(KNOWLEDGE_BASE_DIR):
        print(f"Error: Knowledge base directory not found at '{KNOWLEDGE_BASE_DIR}'.")
        print("Please create it and add your .txt rule files.")
        return

    loader = DirectoryLoader(
        KNOWLEDGE_BASE_DIR,
        glob="**/*.txt",
        loader_cls=TextLoader,
        show_progress=True,
        use_multithreading=True
    )
    documents = loader.load()

    if not documents:
        print(f"No .txt documents found in '{KNOWLEDGE_BASE_DIR}'.")
        print("Please add your clinical rule files to the directory.")
        return

    print(f"Loaded {len(documents)} documents from {KNOWLEDGE_BASE_DIR}")

    # --- 3. Init Embedding Model ---
    print(f"Initializing embedding model...{EMBEDDING_MODEL}")
    try:
        embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    except Exception as e:
        print(f"Error initializing Ollama embeddings: {e}")
        print(f"Please ensure Ollama is running and you have pulled the model: `ollama pull {EMBEDDING_MODEL}`")
        return

    # --- 4. Create Persistent Vector Store ---
    print(f"Creating persistent vector store at {PERSIST_DIR}")
    
    # Check if the persist directory already exists and remove it
    if os.path.exists(PERSIST_DIR):
        print(f"Existing database found at '{PERSIST_DIR}'. Deleting and recreating...")
        shutil.rmtree(PERSIST_DIR)
    
    # Create the vector store
    try:
        db = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            persist_directory=PERSIST_DIR
        )
        print("\n--- Setup Complete ---")
        print(f"Vector database has been created and saved to '{PERSIST_DIR}'.")
        print(f"Total vectors in the database: {db._collection.count()}")
    except Exception as e:
        print(f"Error creating Chroma database: {e}")

if __name__ == "__main__":
    main()