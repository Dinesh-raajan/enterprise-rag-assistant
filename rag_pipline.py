from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
import requests
import uuid

# PDF reader
def extract_pdf_text(pdf_file):
    reader = PdfReader(pdf_file)
    all_text = ""
    for page in reader.pages:
        text = page.extract_text() or "" 
        all_text += text + "\n"

    return all_text


# Text chunk pandrathu
def split_text(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = text_splitter.split_text(text)

    return chunks


# Embedding model loading
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# generate embedding
def generate_embeddings(chunks):

    embeddings = embedding_model.encode(chunks)

    return embeddings


# create chromaDB
client = chromadb.PersistentClient(
    path="./chroma_db"
)

# Get collection to chromDB
def get_customer_collection(customer_id):

    collection = client.get_or_create_collection(
        name=f"customer_{customer_id}"
    )

    return collection


# chunk store pandrathu
def store_documents(chunks, embeddings, collection, filename):

    ids = [str(uuid.uuid4()) for _ in chunks]

    metadatas = [
        {
            "filename": filename,
            "chunk_number": i + 1
        }
        for i in range(len(chunks))
    ]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    return len(chunks)

# relevent chunk retrive pandrathu
def retrieve_documents(question, collection, top_k=3):

    question_embedding = embedding_model.encode(question)

    results = collection.query(
        query_embeddings=[question_embedding.tolist()],
        n_results=top_k
    )
    
    retrieved_docs = results["documents"][0]
    

    return retrieved_docs


# conten + promt create pandrathu
def generate_answer(question, retrieved_docs):

    context = "\n\n".join(retrieved_docs)

    prompt = f"""
    You are an Enterprise RAG Assistant.

    Answer using only the context below.
    If the answer is unavailable, say:
    "I don't have enough information in the provided documents."

    Context:
    {context}

    Customer Question:
    {question}

    Answer:
    """

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "qwen2.5:1.5b",
            "prompt": prompt,
            "stream": False
        },
        timeout=120
    )

    response.raise_for_status()

    return response.json()["response"]

# process uploaded PDF
def process_uploaded_pdf(pdf_file, customer_id, filename):

    collection = get_customer_collection(customer_id)

    pdf_text = extract_pdf_text(pdf_file)

    chunks = split_text(pdf_text)

    embeddings = generate_embeddings(chunks)

    stored_count = store_documents(
        chunks,
        embeddings,
        collection,
        filename
    )

    return stored_count

# Full answer and question
def answer_question(question, customer_id):

    collection = get_customer_collection(customer_id)

    retrieved_docs = retrieve_documents(
        question,
        collection
    )

    answer = generate_answer(
        question,
        retrieved_docs

    )

    return answer

