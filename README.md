# 📊 SNG-Analyzer: A RAG-Based Chatbot for Social Network Graph Analysis

This project is a **Retrieval-Augmented Generation (RAG)** chatbot that answers natural language questions about  **Major Project Report** titled *"SNG-Analyzer: Uncovering Insights through Social Network Graphs"*.

Users can interact through a **Streamlit UI**, and responses are generated using **Google Gemini-Pro** via **LangChain**. Document chunks are retrieved using a **FAISS** vector store and **HuggingFace** embeddings.

---

## 🎥 Demo Video

Watch a full walkthrough of the project here:  
🔗 [Click to View Video](https://www.loom.com/share/ad97b73403094d879be94ba46457a257?sid=3eb8a06d-1ddf-46ab-ae92-3e85769bfed5)

---

## ⚙️ Tech Stack

- **LLM**: Google Gemini-Pro via `langchain-google-genai`
- **Prompting**: `ChatPromptTemplate` from LangChain
- **Embeddings**: `all-MiniLM-L6-v2` (HuggingFace)
- **Vector Store**: FAISS
- **UI**: Streamlit
- **Document Format**: PDF (converted to chunks)
- **RAG Framework**: Custom-built with LangChain components

---
## 🚀 How It Works

1. **Embed Report**  
   Run `ingest.py` to convert your PDF into text chunks and store embeddings in a FAISS index.

2. **User Asks a Question**  
   Through Streamlit, the user enters a question related to the report.

3. **Retrieve Context**  
   `queryvdb.py` fetches the most relevant text chunks from FAISS based on the user's query.

4. **Prompt Construction**  
   The context and question are fed into a dynamic `ChatPromptTemplate`.

5. **LLM Response via Gemini**  
   LangChain's `ChatGoogleGenerativeAI.invoke()` generates an answer from the prompt.

---

## 🔍 Sample Questions You Can Ask

- What is the purpose of the SNG-Analyzer?
- Explain how PageRank is used in the project.
- What is the Louvain method?
- How many communities were detected in the analysis?

---

## 📦 Installation & Setup

1. Clone the repo:

```bash
git clone https://github.com/your-username/sng-analyzer-chatbot.git
cd sng-analyzer-chatbot

