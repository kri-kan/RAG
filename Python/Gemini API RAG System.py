import os
import getpass
from typing import List

# LangChain Imports
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate


# --- Configuration ---
# The path where the Chroma vector database will be stored locally
CHROMA_DB_PATH = "./chroma_db_gemini"
# The embedding model is used to convert text chunks into numerical vectors
EMBEDDING_MODEL = "text-embedding-004"
# The LLM model for answering the final questions
GENERATION_MODEL = "gemini-2.5-flash"

# Mock document content (replace this with your actual document loading logic, e.g., PyPDFLoader)
# This mock content ensures we have something to index for a basic RAG test.
MOCK_DOCUMENT_TEXT = """
The Quantum Leap Project: Final Report Summary.
The QLP team successfully achieved quantum entanglement between two silicon-based qubits at room temperature, a major breakthrough. This was accomplished using a novel thermal isolation technique, documented in Appendix C. The total budget spent was $1.2 million, which was 10% under the initial projection.

Key Personnel: Dr. Aris Thorne (Lead Physicist) and Dr. Lena Hess (Materials Scientist).
The next phase, Project Chronos, will focus on scaling this entanglement to an 8-qubit system. Project Chronos is scheduled to begin in Q3 2025 and requires specialized cooling infrastructure, which is the primary budget driver. Early testing of the new cooling system suggests an efficiency improvement of 45% over standard industrial solutions. The QLP team recommends a direct handover to the Chronos team by the end of Q2 2025.
"""

def setup_environment() -> str:
    """
    Checks for the GEMINI_API_KEY environment variable and ensures it's available.
    Returns the API key string.
    """
    # Check if the key is in the environment
    key_value = os.environ.get("GEMINI_API_KEY")
    
    if not key_value:
        print("--- API Key Setup Required ---")
        print("The GEMINI_API_KEY environment variable is not set.")
        # If not set, prompt the user for it
        key_value = getpass.getpass("Please enter your Gemini API Key: ")
        os.environ["GEMINI_API_KEY"] = key_value
    
    # Final confirmation check
    if key_value and len(key_value) > 10:
        print(f"Environment check passed. Gemini API Key loaded (starts with: {key_value[:4]}... ends with: {key_value[-4:]}).")
        return key_value
    else:
        # This means the key was entered but is somehow invalid or empty.
        print("Warning: Gemini API Key is missing or too short after setup attempt.")
        # Returning an empty string will cause the subsequent API calls to fail.
        return ""


def load_and_index_documents(api_key: str) -> Chroma:
    """
    Phase 2: Loads the document, splits it into chunks, creates embeddings, 
    and stores them in a persistent Chroma vector database.
    
    The 'api_key' is now explicitly passed to the GoogleGenerativeAIEmbeddings constructor.
    """
    print("\n[Phase 2: Indexing Pipeline Started]")

    # --- Step 1: Load and Chunk ---
    # Convert the mock text into a LangChain Document object
    document = Document(page_content=MOCK_DOCUMENT_TEXT, metadata={"source": "QLP Report"})
    
    # Initialize the text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""]
    )
    
    # Split the document into small chunks
    chunks: List[Document] = text_splitter.split_documents([document])
    print(f"-> Document loaded and split into {len(chunks)} chunks.")
    print(f"-> Example chunk (first 100 chars): '{chunks[0].page_content[:100]}...'")

    # --- Step 2: Embeddings Model ---
    # Initialize the Gemini Embeddings client, EXPLICITLY passing the API key
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=api_key 
    )
    print(f"-> Gemini Embedding Model initialized: {EMBEDDING_MODEL}")

    # --- Step 3: Vector Store (ChromaDB) ---
    # Create the vector store from the chunks and persist it to disk.
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DB_PATH
    )
    # Persist the database to ensure it's saved for future sessions
    vector_store.persist()
    print(f"-> ChromaDB created and saved to disk at: {CHROMA_DB_PATH}")

    # Return the retriever instance used to fetch relevant chunks
    return vector_store.as_retriever()


def run_rag_query(retriever, api_key: str):
    """
    Phase 3: Initializes the LLM, sets up the RAG chain, and executes a query.
    
    The 'api_key' is now explicitly passed to the ChatGoogleGenerativeAI constructor.
    """
    print("\n[Phase 3: Retrieval and Generation Started]")

    # --- Step 4: LLM Initialization ---
    # The Chat model also gets the key passed explicitly
    llm = ChatGoogleGenerativeAI(
        model=GENERATION_MODEL,
        google_api_key=api_key 
    )
    print(f"-> Gemini Generation Model initialized: {GENERATION_MODEL}")

    # --- Step 5: Chain Creation ---
    
    # 1. Define the prompt template
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", "You are an expert Q&A assistant. Answer the user's question ONLY based on the provided context below. If the information is not in the context, state 'I cannot answer based on the provided document.'.\n\nCONTEXT:\n{context}"),
        ("user", "{input}"),
    ])

    # 2. Create the document combining chain (how the LLM uses the context)
    document_chain = create_stuff_documents_chain(llm, prompt_template)

    # 3. Create the final retrieval chain (connects retriever to the LLM)
    rag_chain = create_retrieval_chain(retriever, document_chain)
    print("-> RAG Chain successfully created.")

    # --- Execution and Testing ---
    test_query = "What is the primary focus of Project Chronos and what is the status of the cooling infrastructure?"
    print(f"\n-> Running Test Query: {test_query}")
    
    # Invoke the chain
    response = rag_chain.invoke({"input": test_query})
    
    print("\n--- RAG ANSWER ---")
    print(response["answer"])
    print("------------------")
    
    # Optionally, show the source documents retrieved
    print("\n--- SOURCES RETRIEVED (for debugging) ---")
    for doc in response["context"]:
        print(f"- Source: {doc.metadata['source']} | Content Snippet: {doc.page_content[:150]}...")
    print("------------------------------------------")
    


if __name__ == "__main__":
    try:
        # Get the key (from environment or user input)
        gemini_api_key = setup_environment()
        
        # Run Phase 2: Load data, chunk, embed, and index, passing the key
        vector_retriever = load_and_index_documents(gemini_api_key)
        
        # Run Phase 3: Query the system, passing the key
        run_rag_query(vector_retriever, gemini_api_key)
        
    except Exception as e:
        print(f"\nAn error occurred during execution: {e}")
        print("Please ensure your API key is correct and you have an internet connection.")
