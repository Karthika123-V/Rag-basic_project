
import os

from dotenv import load_dotenv
from groq import Groq

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# STEP 1: Load Groq API Key

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("Groq API key not found. Check your .env file.")

client = Groq(api_key=api_key)

# STEP 2: Load PDF

pdf_path = "AI_Concepts_Study_Notes.pdf"

if not os.path.exists(pdf_path):
    raise FileNotFoundError(f"PDF not found: {pdf_path}")

loader = PyPDFLoader(pdf_path)
documents = loader.load()

print("PDF loaded successfully!")
print("Total pages:", len(documents))

# STEP 3: Split PDF into chunks

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

if not chunks:
    raise ValueError("No text found in the PDF.")

print("Total chunks:", len(chunks))


# STEP 4: Extract chunk text

texts = [chunk.page_content for chunk in chunks]

# STEP 5: Load Embedding Model

print("\nLoading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

# STEP 6: Generate Chunk Embeddings

chunk_embeddings = model.encode(texts)

print("Embeddings generated successfully!")

# STEP 7: Get User Question

while True:

    query = input("\nAsk a question about your PDF (type 'exit' to quit): ")

    if query.lower() == "exit":
        print("Thank you for using PDF RAG!")
        break

    if not query.strip():
        print("Please enter a question.")
        continue

# STEP 8: Generate Query Embedding

    query_embedding = model.encode([query])

# STEP 9: Similarity Search

    similarities = cosine_similarity(
        query_embedding,
        chunk_embeddings
    )

# Retrieve top 3 relevant chunks
    top_k = min(3, len(texts))

    best_matches = similarities[0].argsort()[-top_k:][::-1]

    retrieved_context = "\n\n".join(
        texts[index] for index in best_matches
    )

    print("\n--- Retrieved Context ---")
    print(retrieved_context)

# STEP 10: Create Prompt

    prompt = f"""
    Answer the question using only the information
    provided in the PDF context.

    If the answer is not available in the context,
    clearly say that the PDF does not contain the answer.

    PDF Context:
    {retrieved_context}

    Question:
    {query}
    """

# STEP 11: Generate Answer Using Groq

    print("\nGenerating answer using Groq...")

    try:

        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",

            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful PDF question-answering assistant. "
                        "Answer only using the provided PDF context. "
                        "Do not invent information. "
                        "If the context does not contain the answer, "
                        "say that the PDF does not contain the answer."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            temperature=0.3,
            max_completion_tokens=1024
        )

# STEP 12: Display Final Answer

        answer = response.choices[0].message.content

        print("\n------------- AI ANSWER -------------")
        print(answer)

        print("\n===============================")

    except Exception as e:
        print("\nGroq API Error:", e)
