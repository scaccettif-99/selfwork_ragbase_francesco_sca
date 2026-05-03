import os
from dotenv import load_dotenv
from openai import OpenAI
import chromadb
from chromadb.utils import embedding_functions

# --- 1. CONFIGURAZIONE ---

load_dotenv('.env')
openai_key = os.environ['OPENAI_API_KEY']

# Funzione di embedding con OpenAI

openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=openai_key,
    model_name="text-embedding-3-small"
)

# --- 2. LETTURA DEI CV ---

documents_dir = "resumes"
documents = []
metadatas = []
ids = []
id = 0

for filename in os.listdir(documents_dir):
    if filename.endswith(".txt"):
        with open(os.path.join(documents_dir, filename), 'r') as file:
            chunks = file.read().replace('\n', '.').split('### ')
            for chunk in chunks:
                if not chunk.isspace() and not chunk == "":
                    documents.append(chunk)
                    metadatas.append({"source": filename, "info": chunks[1]})
                    ids.append(str(id))
                    id += 1

print(f"Caricati {len(documents)} chunks da {len(set(m['source'] for m in metadatas))} CV")

# --- 3. CREAZIONE DEL VECTOR DATABASE ---
chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(
    name="CVs",
    embedding_function=openai_ef
)

collection.add(
    documents=documents,
    metadatas=metadatas,
    ids=ids
)

print(f"Inseriti {collection.count()} documenti nella collection")

# --- 4. RICERCA SEMANTICA ---
user_question = input("Cosa stai cercando? ")

results = collection.query(
    query_texts=[user_question],
    n_results=1
)

print(f"\nProfilo trovato nel file: {results['metadatas'][0][0]['source']}")

# --- 5. COSTRUZIONE DEL PROMPT CON CONTESTO ---
context = f"CONTESTO: nome file {results['metadatas'][0][0]['source']} ecco il paragrafo piu' significativo: {results['documents'][0][0]} ricorda sempre di menzionare il candidato all'inizio e i dati personali alla fine per il contatto, ti lascio tutto qui: {results['metadatas'][0][0]['info']}"

prompt = f"""Dato il seguente contesto {context} rispondi alla domanda dell'utente {user_question} 
spiegando che nel file individuato c'e' il profilo piu' adatto. 
Argomenta la scelta utilizzando il contenuto del testo individuato nel contesto
"""

# --- 6. RISPOSTA DEL MODELLO ---
client = OpenAI(api_key=openai_key)

completion = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "system", "content": "Sei un assistente HR, specializzato nella ricerca di profili professionali"},
        {"role": "user", "content": prompt}
    ]
)

print("\n" + completion.choices[0].message.content)