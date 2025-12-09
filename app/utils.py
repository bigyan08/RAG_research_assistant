# loading data -> using embeddings -> storing vector
from .config import JSON_DATA_PATH, EMBEDDINGS_MODEL, VECTOR_PATH,system_prompt,LLM_MODEL
import json
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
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
    
def prompt(sys_prompt=system_prompt):
    answer_prompt = ChatPromptTemplate.from_messages([
                    ("system", sys_prompt),
                    MessagesPlaceholder("chat_history"),
                    ("human", """Use the following context to answer the question.

                    Context:
                    {context}

                    Question: {input}

                    Answer:""") 
                    ])

    retriever_prompt = ChatPromptTemplate.from_messages([
                    ("system","Rewrite the user query using the chat history if needed. Do NOT answer."),
                    MessagesPlaceholder("chat_history"),
                    ("human", "{input}")
                    ])
    return answer_prompt, retriever_prompt
    

