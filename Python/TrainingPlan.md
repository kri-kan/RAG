# **60-Minute RAG System Training Plan: Hosted Gemini API Integration**

Target Audience: Full-Stack Developer  
Tools: VS Code, Python 3.10+, Google AI Studio/Gemini API Key, LangChain, ChromaDB  
**Pre-requisite:** Obtain your Gemini API key from Google AI Studio and set it as an environment variable in your terminal before running the script: export GEMINI_API_KEY="YOUR_API_KEY_HERE".

## **Phase 1: Preparation and Theory (15 Minutes)**

| Time             | Activity                         | Goal & Notes                                                                                                                                                                                                                                                                                  |
| :--------------- | :------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **0:00 \- 0:05** | **Environment Setup**            | Create a project folder (gemini-rag), a virtual environment (python \-m venv .venv), and activate it.                                                                                                                                                                                         |
| **0:05 \- 0:10** | **Dependency Installation**      | Install the necessary libraries using pip. This now includes langchain-google-genai, chromadb, and a document loader (e.g., pypdf or unstructured). <br> **pip install langchain-google-genai chromadb langchain langchain_community** <br> **PS : $env:GEMINI_API_KEY= "YOUR_API_KEY_HERE"** |
| **0:10 \- 0:15** | **RAG Core Theory: The 5 Steps** | Understand the pipeline: **L**oad → **C**hunk → **E**mbed → **R**etrieve → **G**enerate (L-C-E-R-G).                                                                                                                                                                                          |

## **Phase 2: Indexing Pipeline (20 Minutes)**

This phase is the "Augmentation" part—preparing your knowledge base.

| Time             | Step (Code in hosted_rag_system.py) | Description                                                                                                                                                                                            |
| :--------------- | :---------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **0:15 \- 0:20** | **Step 1: Load and Chunk**          | Use TextLoader (or PyPDFLoader) to read your custom document. Use RecursiveCharacterTextSplitter to break the text into small, overlapping chunks (e.g., 500 chars with 100 overlap).                  |
| **0:20 \- 0:25** | **Step 2: Embeddings Model**        | Initialize the Gemini embedding model: GoogleGenerativeAIEmbeddings(model="text-embedding-004"). This is a powerful model that runs via the API.                                                       |
| **0:25 \- 0:35** | **Step 3: Vector Store (ChromaDB)** | Initialize ChromaDB, feeding it the chunks and the embedding model. Chroma calculates the vectors for all chunks and stores them locally on your PC. This indexed database will be your **Retriever**. |

## **Phase 3: Retrieval and Generation (20 Minutes)**

This phase is the "Query" part—answering the user's question.

| Time             | Step (Code in hosted_rag_system.py) | Description                                                                                                                                                                                                                             |
| :--------------- | :---------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **0:35 \- 0:40** | **Step 4: LLM Initialization**      | Initialize the hosted LLM using ChatGoogleGenerativeAI and specify a model (e.g., model="gemini-2.5-flash"). This uses your API key automatically via the environment variable.                                                         |
| **0:40 \- 0:50** | **Step 5: Chain Creation**          | Use LangChain to combine the components: 1\. Create a stuff chain (formats the prompt with retrieved documents). 2\. Create the final **Retrieval Chain** by linking the **Retriever** (ChromaDB) to the **Generation Model** (Gemini). |
| **0:50 \- 0:55** | **Execution and Testing**           | Define a test query that _requires_ knowledge from your document. Execute the chain and print the result.                                                                                                                               |

## **Phase 4: Review and Next Steps (5 Minutes)**

| Time             | Activity                     | Description                                                                                                                                                                         |
| :--------------- | :--------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **0:55 \- 1:00** | **Concept Review & Scaling** | Confirm the output is "grounded" in your document. Discuss next steps: adding chat history (ConversationalRetrievalChain) or integrating a full frontend (like Streamlit or Flask). |

**Total Time: 60 Minutes**
