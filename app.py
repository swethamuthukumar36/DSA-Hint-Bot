from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Load file
with open("data/dsa_notes.txt", "r", encoding="utf-8") as f:
    text = f.read()

# 🔥 MANUAL SPLIT (PERFECT CHUNKS)
chunks = [chunk.strip() for chunk in text.split("###") if chunk.strip()]

# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Vector DB
db = FAISS.from_texts(chunks, embeddings)

print("Vector DB created successfully!")

# Query
query = input("Ask your question: ")
docs = db.similarity_search(query, k=1)

print("\nANSWER FROM NOTES:")

if docs:
    print(docs[0].page_content.strip())
else:
    print("No relevant answer found.")