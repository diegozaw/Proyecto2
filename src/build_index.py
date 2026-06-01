import json
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# Cargar variables de entorno
load_dotenv()

client = OpenAI()

# Archivos
INPUT_FILE = "data/faq_document.txt"
OUTPUT_FILE = "storage/embeddings.json"

def load_document(file_path):
    """
    Lee el documento FAQ completo.
    """

    with open(file_path, "r", encoding="utf-8") as file:
        return file.read()
    

def create_chunks(text, chunk_size=500, overlap=50):
    """
    Divide el texto en fragmentos con solapamiento.
    """

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


text = load_document(INPUT_FILE)

chunks = create_chunks(text)

def get_embedding(text):
    """
    Genera un embedding usando OpenAI.
    """

    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )

    return response.data[0].embedding

def save_index(chunks, embeddings):
    """
    Guarda chunks y embeddings en un archivo JSON.
    """

    data = []

    for chunk, embedding in zip(chunks, embeddings):

        data.append({
            "chunk": chunk,
            "embedding": embedding
        })

    Path("storage").mkdir(exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2
        )



text = load_document(INPUT_FILE)

chunks = create_chunks(text)

print(f"Cantidad de chunks: {len(chunks)}")

embeddings = []

for i, chunk in enumerate(chunks):

    print(f"Generando embedding {i+1}/{len(chunks)}")

    embedding = get_embedding(chunk)

    embeddings.append(embedding)

save_index(chunks, embeddings)

print("Índice generado correctamente")