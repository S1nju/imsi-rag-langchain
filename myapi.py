from fastapi import FastAPI,HTTPException,status,Path
from typing import Optional
from pydantic import BaseModel
from langchainutils.main import insert_application_logs,get_chat_history,rag_chain
import uuid
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or ["*"] for testing
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
class ChatMessage(BaseModel):
    message: str
    session_id: Optional[str] = None
class ResponseModel(BaseModel):
    response: str
    session_id: str

@app.get("/")
def root():
    return {"Hello": "World"}

@app.post("/chat",response_model=ResponseModel)
def chat(chat_message: ChatMessage):
    if not chat_message.message:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Message cannot be empty")
    if chat_message.session_id is None or chat_message.session_id.strip() == "":
        session_id = str(uuid.uuid4())
    else:
        session_id = chat_message.session_id
    chat_history = get_chat_history(session_id)
    response = rag_chain.invoke({"input": chat_message.message, "chat_history": chat_history})
    print(response)
    response = response['answer']
    
    # Log the conversation to database
    insert_application_logs(session_id, chat_message.message, response, "falcon3")
    
    print(f"Generated response: {response}")
    return {"response": response, "session_id": session_id}
