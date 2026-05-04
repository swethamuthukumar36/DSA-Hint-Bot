import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Load notes
with open("data/dsa_notes.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Manual splitting (same as backend)
chunks = [chunk.strip() for chunk in text.split("###") if chunk.strip()]

# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Vector DB
db = FAISS.from_texts(chunks, embeddings)

# UI Title
st.title("🧠 DSA Hint Bot (Week 1)")

st.write("Ask any DSA question based on your notes 👇")

# Input box
query = st.text_input("Enter your question:")

# Button
if st.button("Get Answer"):
    if query:
        docs = db.similarity_search(query, k=1)

        if docs:
            st.success(docs[0].page_content.strip())
        else:
            st.warning("No relevant answer found.")
    else:
        st.warning("Please enter a question!")