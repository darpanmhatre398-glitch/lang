from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
import json
import os

# --- Config ---
FILE_PATH = "gsv.json"
CHROMA_DB_PATH = "./chroma_s1000d"
OLLAMA_EMBED_MODEL = "nomic-embed-text"


# --- 1. Load & Flatten S1000D JSON into LangChain Documents ---
def load_s1000d_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        systems = json.load(f)

    documents = []

    for system in systems:
        system_letter = system["system_letter"]
        system_title = system["system_title"]

        for subsystem in system.get("subsystems", []):
            subsystem_code = subsystem["system_code"]
            subsystem_title = subsystem["title"]

            for sub in subsystem.get("sub_subsystems", []):
                sub_code = sub["subsystem_code"]
                sub_title = sub["title"]
                definition = sub.get("definition")

                # Skip if no definition is provided
                if not definition:
                    continue

                metadata = {
                    "system_letter": system_letter,
                    "system_title": system_title,
                    "subsystem_code": subsystem_code,
                    "subsystem_title": subsystem_title,
                    "sub_subsystem_code": sub_code,
                    "sub_subsystem_title": sub_title,
                }

                documents.append(Document(page_content=definition, metadata=metadata))

    return documents


# --- 2. Main Script ---
if __name__ == "__main__":
    if not os.path.exists(FILE_PATH):
        print(f"❌ Error: '{FILE_PATH}' not found.")
        exit()

    print("📄 Loading and flattening S1000D JSON...")
    documents = load_s1000d_json(FILE_PATH)
    print(f"✅ Loaded {len(documents)} documents with definitions.")

    # --- 3. Create Embeddings and Vector Store ---
    print(f"🧠 Generating embeddings with Ollama model: {OLLAMA_EMBED_MODEL}...")
    embeddings = OllamaEmbeddings(model=OLLAMA_EMBED_MODEL)

    print(f"💾 Creating and saving Chroma vector store at: {CHROMA_DB_PATH}")
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=CHROMA_DB_PATH
    )
    vectorstore.persist()
    print("✅ Vector store created and persisted successfully.")
