# loading data -> using embeddings -> storing vector
from src.config import JSON_DATA_PATH, EMBEDDINGS_MODEL, VECTOR_PATH
import json
from langchain_community.vectorstores import FAISS

def create_data_list(path=JSON_DATA_PATH):
    texts = []
    ids = []
    with open(path, "r") as f:
        for line in f:
            if line.strip():  # skip empty lines
                entry = json.loads(line)
                
                # Extract relevant text
                text = " ".join(["Title: ",entry.get("title",""), "Abstract: ",entry.get("abstract","")])
                texts.append(text)
                ids.append(entry.get("id",""))
    
    return texts,ids


def create_store_vector():
    texts , _ = create_data_list()
    vector_store = FAISS.from_texts(texts=texts, embedding=EMBEDDINGS_MODEL)
    vector_store.save_local("faiss_index") 
    return vector_store


def load_vector(path=VECTOR_PATH):
    vector_store = FAISS.load_local(path,EMBEDDINGS_MODEL,allow_dangerous_deserialization=True)
    return vector_store
    


