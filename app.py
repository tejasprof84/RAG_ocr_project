import streamlit as st
from groq import Groq
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import os

load_dotenv()

# --- Clients ---
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index("idp-docs")

# --- Embedding model (runs locally, free) ---
embedder = SentenceTransformer("all-MiniLM-L6-v2")  # produces 384-dim vectors

# --- Hardcoded document ---
sample_text = """
An invoice is a document issued by a seller to a buyer.
It lists products or services provided, quantities, and prices.
Invoice number INV-2024-001 is for 3 units of Product A at Rs.500 each.
Total amount due is Rs.1500. Payment due within 30 days.
Seller: ABC Supplies Pvt Ltd. Buyer: XYZ Retail Store.
Payment method accepted: NEFT, UPI, Cheque.
Late payment attracts 2% penalty per month.
"""

# --- Chunk + embed + store in Pinecone (runs once) ---
@st.cache_resource
def load_index():
    chunks = [sample_text[i:i+200] for i in range(0, len(sample_text), 200)]
    vectors = embedder.encode(chunks).tolist()

    # Upsert into Pinecone
    upsert_data = [(f"chunk-{i}", vectors[i], {"text": chunks[i]}) for i in range(len(chunks))]
    index.upsert(vectors=upsert_data)

    return chunks

chunks = load_index()

# --- UI ---
st.title("Intelligent Document Assistant")
st.success("Document embedded and stored in Pinecone.")

question = st.text_input("Ask a question:", placeholder="e.g. Who is the seller?")

if question:
    # Embed the question
    question_vector = embedder.encode([question]).tolist()[0]

    # Search Pinecone for most relevant chunk
    results = index.query(vector=question_vector, top_k=2, include_metadata=True)
    relevant_chunks = [r["metadata"]["text"] for r in results["matches"]]
    context = " ".join(relevant_chunks)

    # Send to Groq
    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "Answer using only the document context. Be concise."},
            {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}"}
        ]
    )

    answer = response.choices[0].message.content    
    st.success(f"Answer: {answer}")

    # Show which chunks were used (great for interviews — shows you understand retrieval)
    with st.expander("See retrieved chunks"):
        for i, chunk in enumerate(relevant_chunks):
            st.write(f"Chunk {i+1}: {chunk}")