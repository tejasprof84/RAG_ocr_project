import streamlit as st
from PIL import Image
from dotenv import load_dotenv
from groq import Groq
import os

load_dotenv() 

client =  Groq(api_key=os.getenv("GROQ_API_KEY"))


st.title("Intelligent Document Assistant")
st.write("Upload a document image to get started")


upload_file = st.file_uploader("",type=["jpg","jpeg",'png'])

if upload_file is not None:
    image = Image.open(upload_file)
    st.image(image,caption="upload document", width="stretch")
    st.success("Image received! Processing coming soon...")



# Hardcoded sample document — no file reading yet
sample_text = """
An invoice is a document issued by a seller to a buyer.
It lists products or services provided, quantities, and prices.
Invoice number INV-2024-001 is for 3 units of Product A at Rs.500 each.
Total amount due is Rs.1500. Payment due within 30 days.
"""

#chunk it split every 200 character 
chunks = [sample_text[i:i+200] for i in range(0,len(sample_text),200)]

st.write(f"Documents split into {len(chunks)} chunks")
for i , chunk in enumerate(chunks):
    st.write(f"Chunk {i+1}: {chunk}")   
