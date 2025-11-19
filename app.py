import os
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.prompts import ChatPromptTemplate
from Embeddings.queryvdb import retrieve_text_chunks
from langchain.schema import HumanMessage

# Load API key
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Streamlit UI
st.set_page_config(page_title="RAG Chatbot ", layout="wide")
st.title("🤖 RAG Chatbot")
query = st.text_input("💬 Ask your question:")
btn = st.button("Ask", key="btn_ask")
if btn:
    with st.spinner("🔍 Retrieving context..."):
        context = retrieve_text_chunks(query)
    # Build dynamic chat prompt
    chat_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert project analyzer which analyze the user's question and answer it  based on the context retrive and give answer in short and simple."),
        ("human", "Context:\n{context}"),
        ("human", "Question: {question}")
    ])
    messages = chat_prompt.format_messages(context=context, question=query)
  
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=GOOGLE_API_KEY
    )
    with st.spinner("💡 Generating answer..."):
        response = llm.invoke(messages)  
        answer = response.content
        st.success("Answer:")
        st.markdown(answer)
else:
    st.warning("Please enter your question above and click Ask.")
