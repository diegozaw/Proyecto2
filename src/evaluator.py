import json

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()


def evaluate_answer(question, answer, chunks):

    prompt = f"""
Eres un evaluador de sistemas RAG.

Debes evaluar la calidad de la respuesta considerando:

1. Relevancia de los chunks recuperados respecto a la pregunta.
2. Calidad de la respuesta generada.
3. Completitud de la respuesta.

Pregunta:
{question}

Respuesta:
{answer}

Chunks recuperados:
{json.dumps(chunks, ensure_ascii=False)}

Devuelve únicamente un JSON válido con este formato:

{{
  "score": 0-10,
  "reason": "explicación detallada"
}}

El campo reason debe tener al menos 50 caracteres.
"""

    response = client.responses.create(
        model="gpt-4.1-mini",
        input=prompt
    )

    return response.output_text


def main():

    question = "¿Cómo solicito vacaciones?"

    answer = (
        "Para solicitar vacaciones debes ingresar "
        "al módulo de ausencias y seleccionar la "
        "opción correspondiente."
    )

    chunks = [
        "¿Cómo solicito vacaciones? Para solicitar vacaciones ingresa al módulo de ausencias.",
        "¿Cómo consulto mi saldo de vacaciones? El saldo puede consultarse en el módulo de ausencias."
    ]

    evaluation = evaluate_answer(
        question,
        answer,
        chunks
    )

    print("\nEVALUACION\n")
    print(evaluation)


if __name__ == "__main__":
    main()