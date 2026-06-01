import json
import numpy as np

from dotenv import load_dotenv
from openai import OpenAI

# ----------------------------------
# CONFIGURACION
# ----------------------------------

load_dotenv()

client = OpenAI()

INDEX_FILE = "storage/embeddings.json"

# ----------------------------------
# CARGAR INDICE
# ----------------------------------

def load_index():

    with open(INDEX_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


# ----------------------------------
# GENERAR EMBEDDING
# ----------------------------------

def get_embedding(text):

    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )

    return response.data[0].embedding


# ----------------------------------
# SIMILITUD COSENO
# ----------------------------------

def cosine_similarity(vec1, vec2):

    vec1 = np.array(vec1)
    vec2 = np.array(vec2)

    return np.dot(vec1, vec2) / (
        np.linalg.norm(vec1) *
        np.linalg.norm(vec2)
    )


# ----------------------------------
# BUSQUEDA VECTORIAL
# ----------------------------------

def search_chunks(question, index, top_k=3):

    question_embedding = get_embedding(question)

    results = []

    for item in index:

        score = cosine_similarity(
            question_embedding,
            item["embedding"]
        )

        results.append({
            "score": score,
            "chunk": item["chunk"]
        })

    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return results[:top_k]


# ----------------------------------
# GENERAR RESPUESTA CON LLM
# ----------------------------------

def generate_answer(question, chunks):

    context = "\n\n".join(chunks)

    prompt = f"""
Responde la pregunta utilizando únicamente la información proporcionada.

CONTEXTO:
{context}

PREGUNTA:
{question}
"""

    response = client.responses.create(
        model="gpt-4.1-mini",
        input=prompt
    )

    return response.output_text


# ----------------------------------
# MAIN
# ----------------------------------

def main():

    index = load_index()

    question = input("Ingrese una pregunta: ")

    results = search_chunks(
        question,
        index,
        top_k=3
    )

    related_chunks = []

    for result in results:
        related_chunks.append(result["chunk"])

    answer = generate_answer(
        question,
        related_chunks
    )

    output = {
        "user_question": question,
        "system_answer": answer,
        "chunks_related": related_chunks
    }

    print("\nRESULTADO\n")

    print(
        json.dumps(
            output,
            ensure_ascii=False,
            indent=2
        )
    )


if __name__ == "__main__":
    main()