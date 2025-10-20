from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

# --- Config ---
CHROMA_DB_PATH = "./chroma_s1000d"
OLLAMA_MODEL = "llama3"
EMBED_MODEL = "nomic-embed-text"

# --- 1. Load the Vector Store ---
print("🔍 Loading vector store...")
embedding = OllamaEmbeddings(model=EMBED_MODEL)
vectorstore = Chroma(persist_directory=CHROMA_DB_PATH, embedding_function=embedding)
retriever = vectorstore.as_retriever()

# --- 2. Create the Prompt Template ---
prompt = ChatPromptTemplate.from_template("""
You are a technical assistant for the S1000D specification.

Answer the following question using the provided context. If the context does not contain the answer, say "I don't know".

Context:
{context}

Question: {question}
""")

# --- 3. LLM & RAG Chain ---
llm = Ollama(model=OLLAMA_MODEL)

rag_chain = (
    {"context": retriever | RunnablePassthrough(), "question": RunnablePassthrough()}
    | prompt
    | llm
)

# --- 4. Ask a Question ---
while True:
    question = input("\n🧠 Ask your S1000D question (or 'exit'): ").strip()
    if question.lower() in ["exit", "quit"]:
        break

    answer = rag_chain.invoke(question)
    print(f"\n🤖 Answer:\n{answer}\n")
