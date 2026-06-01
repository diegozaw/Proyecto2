# Proyecto 2 - Sistema RAG para FAQ

## Descripción

Este proyecto implementa un sistema de Recuperación Aumentada por Generación (RAG, Retrieval-Augmented Generation) para responder preguntas sobre un documento de preguntas frecuentes (FAQ). El sistema procesa un documento de texto, lo divide en fragmentos (chunks), genera embeddings vectoriales utilizando OpenAI y almacena dichos embeddings para realizar búsquedas semánticas.

Cuando un usuario realiza una consulta, la pregunta se convierte en un embedding, se buscan los fragmentos más similares mediante similitud coseno y posteriormente se envían esos fragmentos como contexto a un modelo de lenguaje (LLM) para generar una respuesta fundamentada en la información recuperada.

Este enfoque permite trabajar con bases de conocimiento actualizables sin necesidad de reentrenar el modelo y proporciona transparencia sobre el contexto utilizado para generar las respuestas.

---

## Estructura del proyecto

```text
Proyecto2/
│
├── data/
│   └── faq_document.txt
│
├── outputs/
│   └── sample_queries.json
│
├── src/
│   ├── build_index.py
│   └── query.py
│   └── evaluator.py
│
├── storage/
│   └── embeddings.json
│
├── .env.example
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Requisitos

- Python 3.13 o superior
- Cuenta OpenAI
- API Key de OpenAI

---

## Instalación

### 1. Clonar el repositorio

```bash
git clone <url-del-repositorio>
cd Proyecto2
```

### 2. Crear entorno virtual

```bash
python -m venv .venv
```

### 3. Activar entorno virtual

#### Windows (Git Bash)

```bash
source .venv/Scripts/activate
```

#### Windows (PowerShell)

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Instalar dependencias

```bash
pip install -r requirements.txt
```

---

## Configuración

Crear un archivo `.env` en la raíz del proyecto:

```env
OPENAI_API_KEY=tu_api_key
```

También se incluye un archivo `.env.example` como referencia.

---

## Modelos utilizados

### Embeddings

Se utilizó el modelo:

```text
text-embedding-3-small
```

para generar las representaciones vectoriales de los chunks y de las consultas de usuario.

### Generación de respuestas

Se utilizó el modelo:

```text
gpt-4.1-mini
```

para generar las respuestas finales a partir del contexto recuperado mediante búsqueda vectorial.

### Evaluación

El agente evaluador también utiliza:

```text
gpt-4.1-mini
```

para analizar la calidad de las respuestas generadas por el sistema RAG.

---

## Pipeline de Indexación

El pipeline de indexación realiza las siguientes etapas:

1. Carga del documento FAQ.
2. Segmentación en chunks.
3. Generación de embeddings mediante OpenAI.
4. Almacenamiento de chunks y embeddings en un archivo JSON.

Ejecutar:

```bash
python src/build_index.py
```

El resultado se almacena en:

```text
storage/embeddings.json
```

---

## Pipeline de Consulta

El pipeline de consulta realiza las siguientes etapas:

1. Recibe una pregunta del usuario.
2. Genera el embedding de la consulta.
3. Ejecuta una búsqueda vectorial k-NN.
4. Recupera los chunks más relevantes.
5. Construye el contexto.
6. Genera una respuesta utilizando un LLM.

Ejecutar:

```bash
python src/query.py
```

---

## Ejemplo de uso

Pregunta:

```text
¿Cómo solicito vacaciones?
```

Salida:

```json
{
  "user_question": "¿Cómo solicito vacaciones?",
  "system_answer": "Para solicitar vacaciones, debes ingresar al módulo de ausencias y seleccionar la opción correspondiente.",
  "chunks_related": [
    "...",
    "...",
    "..."
  ]
}
```

---

## Estrategia de Chunking

Se utilizó una estrategia de tamaño fijo con solapamiento (overlap). Esta técnica permite preservar contexto entre fragmentos consecutivos y minimizar la pérdida de información durante la recuperación semántica.

Parámetros utilizados:

```python
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
```

---

## Método de Búsqueda Vectorial

Se implementó una búsqueda k-Nearest Neighbors (k-NN) utilizando similitud coseno.

La similitud coseno fue seleccionada porque es una métrica ampliamente utilizada para comparar embeddings semánticos, permitiendo recuperar los fragmentos más relacionados con la consulta del usuario.

Se recuperan los 3 fragmentos más relevantes (`top_k = 3`) para construir el contexto enviado al modelo.

---

## Arquitectura RAG

Este proyecto utiliza una arquitectura RAG (Retrieval-Augmented Generation).

El proceso consta de dos etapas:

1. Recuperación (Retrieval):
   - Conversión de la pregunta a embedding.
   - Búsqueda vectorial.
   - Recuperación de los chunks más relevantes.

2. Generación (Generation):
   - Construcción del contexto.
   - Generación de respuesta mediante un LLM.

Beneficios:

- Conocimiento actualizable sin reentrenamiento.
- Mayor transparencia.
- Respuestas fundamentadas en el contenido recuperado.
- Mejor aprovechamiento del contexto disponible.

---

## Dependencias principales

- openai
- numpy
- python-dotenv

Las versiones exactas se encuentran especificadas en `requirements.txt`.

---

