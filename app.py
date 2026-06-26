import streamlit as st
from groq import Groq
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import os
from PIL import Image
import pytesseract # to extract text from image

load_dotenv()

TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

# --- Clients ---
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index("idp-docs")

# --- Embedding model (runs locally, free) ---
embedder = SentenceTransformer("all-MiniLM-L6-v2")  # produces 384-dim vectors

# --- Hardcoded document ---
sample_text = """
Retail receipt from FreshMart Superstore.
Receipt number RCPT-2026-117.
Date of purchase: 26 June 2026.
Customer name: Ramesh Kumar.
Items purchased: 2 liters of milk at Rs.60 each, 1 bread packet at Rs.40, and 3 apples at Rs.25 each.
Subtotal: Rs.235.
GST applied: Rs.12.
Total amount paid: Rs.247.
Payment method: UPI.
Store location: Indiranagar, Bengaluru.
Cashier name: Neha.
"""

document_text = sample_text

# --- Chunk + embed + store in Pinecone (runs once) ---
@st.cache_resource
def load_index(document_text):
    chunks = [document_text[i:i+200] for i in range(0, len(document_text), 200)]
    vectors = embedder.encode(chunks).tolist()

    # Upsert into Pinecone
    upsert_data = [(f"chunk-{i}", vectors[i], {"text": chunks[i]}) for i in range(len(chunks))]
    index.upsert(vectors=upsert_data)

    return chunks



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


uploaded_file = st.file_uploader(
    "Upload a document image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded Document", use_container_width=True)
    st.success("Image uploaded successfully.")

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    if not os.path.exists(pytesseract.pytesseract.tesseract_cmd):
        st.error("Tesseract OCR was not found. Install it or update the configured path in app.py.")
    else:
        extracted_text = pytesseract.image_to_string(image)

        st.subheader("Extracted Text")
        st.write(extracted_text)
        
        if extracted_text.strip():
            document_text = extracted_text

chunks = load_index(document_text)