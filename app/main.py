from uuid import uuid4
from langchain_classic.chains import create_history_aware_retriever
from langchain_core.runnables import RunnableParallel
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from .config import LLM_MODEL, VECTOR_PATH
from .utils import load_vector, prompt
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel
from typing import Optional
from fastapi import FastAPI

app = FastAPI(title="RAG Research Assistant")

chat_sessions: dict[str,list] = {} # simple dictionary to store chat history per session

vector_store = load_vector()
retriever = vector_store.as_retriever()
answer_prompt,retriever_prompt = prompt()
history_aware_retriever = create_history_aware_retriever(LLM_MODEL, retriever, retriever_prompt)
question_answer_chain = create_stuff_documents_chain( llm=LLM_MODEL, prompt=answer_prompt)

rag_chain = (
    RunnableParallel({
        "input": lambda d: d["input"],
        "chat_history": lambda d: d["chat_history"],
        "context": lambda d: history_aware_retriever.invoke({
            "chat_history": d["chat_history"],
            "input": d["input"],
        })
    })
    | question_answer_chain
)


class QueryRequest(BaseModel):
    query:str
    session_id: Optional[str] = None


class QueryResponse(BaseModel):
    response:str
    session_id: str

@app.post("/chat",response_model = QueryResponse)
def chat(request: QueryRequest):
    session_id = request.session_id or str(uuid4())
    if session_id not in chat_sessions:
        chat_sessions[session_id] = []
    
    chat_history = chat_sessions[session_id]

    #run the chain
    response = rag_chain.invoke({
        "input":request.query,
        "chat_history":chat_history
    })

    #update history
    chat_history.extend([
        HumanMessage(content=request.query),
        AIMessage(content=response),
    ])

    return QueryResponse(response=response,session_id=session_id)


@app.delete("/chat/{session_id}")
def clear_history(session_id: str):
    if session_id in chat_sessions:
        del chat_sessions[session_id]
    return {"message": "Session cleared"}
