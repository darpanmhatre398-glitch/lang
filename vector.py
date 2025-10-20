import os
from langchain_community.document_loaders import JSONLoader
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

# --- Configuration ---
FILE_PATH = "gsv.json"
OLLAMA_EMBEDDING_MODEL = "nomic-embed-text" # Using a dedicated embedding model
CHROMA_DB_PATH = "./chroma_db_gsv"

# --- 1. Load the Document ---

def metadata_extractor(record: dict, metadata: dict) -> dict:
    """Extracts metadata from the JSON record."""
    # Customize this function based on your gsv.json structure.
    # For example, if each record has an 'id' and 'name' field:
    if "id" in record:
        metadata["source_id"] = record["id"]
    if "title" in record:
        metadata["title"] = record["title"]
    return metadata

def create_vector_store():
    # Load JSON data. The jq_schema helps flatten and select the content.
    # Replace the jq_schema if your JSON structure is different.
    # For a list of top-level objects, use '$[]'
    print(f"Loading data from {FILE_PATH}...")
    loader = JSONLoader(
        file_path=FILE_PATH,
        # Assumes gsv.json is a list of objects at the root.
        jq_schema='$[]', 
        text_content=False, # Set to True if the whole object is the content
        metadata_func=metadata_extractor
    )
    data = loader.load()
    print(f"Loaded {len(data)} document chunks (before splitting).")


    # --- 2. Split Documents into Chunks ---
    
    # Use a splitter to break documents into smaller, meaningful chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        is_separator_regex=False,
    )
    docs = text_splitter.split_documents(data)
    print(f"Split into {len(docs)} chunks for embedding.")

    
    # --- 3. Create Embeddings ---

    # Use Ollama to generate embeddings (numerical representations)
    print(f"Initializing Ollama Embeddings with model: {OLLAMA_EMBEDDING_MODEL}...")
    ollama_embeddings = OllamaEmbeddings(model=OLLAMA_EMBEDDING_MODEL)
    
    
    # --- 4. Store Embeddings in Chroma DB ---

    # Create and persist the vector store
    print(f"Creating and persisting Chroma DB at {CHROMA_DB_PATH}...")
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=ollama_embeddings,
        persist_directory=CHROMA_DB_PATH
    )
    
    # Save the changes to disk
    vectorstore.persist()
    print("\n✅ Vector store created and saved successfully!")
    print(f"The vector store is now ready for retrieval and RAG tasks.")

# --- Execution ---
if __name__ == "__main__":
    if not os.path.exists(FILE_PATH):
        print(f"Error: The file '{FILE_PATH}' was not found.")
        print("Please ensure your gsv.json file is in the same directory.")
    else:
        create_vector_store()