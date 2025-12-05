import os
import warnings
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama.llms import OllamaLLM
from langchain_core.output_parsers import StrOutputParser
import sqlite3
from chromadb import Client, PersistentClient
from langchain_core.prompts import MessagesPlaceholder
from langchain.chains.retrieval import create_retrieval_chain,create_retrieval_chain
from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain.chains.combine_documents import create_stuff_documents_chain 
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'  
os.environ['TOKENIZERS_PARALLELISM'] = 'false'  
os.environ['LANGCHAIN_TRACING_V2']='true'
os.environ['LANGCHAIN_API_KEY']=''
os.environ['LANGCHAIN_PROJECT']='ingc'

model = OllamaLLM(model="falcon3:3b")
output_parser = StrOutputParser()


def pdf2str(docs):
  return "\n\n".join(doc.page_content for doc in docs)+"\n\n Metadata: ".join(str(doc.metadata) for doc in docs)
DB_NAME = "ingc.db"

def get_db_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn

def insert_application_logs(session_id,user_q , gpt_r,model):
    conn = get_db_connection()
    conn.execute('''
     INSERT INTO application_logs(session_id,user_query,gpt_response,model) VALUES (?,?,?,?)
     ''', (session_id,user_q,gpt_r,model))
    conn.commit()
def get_chat_history(session_id):
    conn = get_db_connection()
    cursor= conn.cursor()
    cursor.execute('SELECT user_query , gpt_response FROM application_logs WHERE  session_id = ? ORDER BY created_at',(session_id,))
    messages = []
    for row in cursor.fetchall():
        messages.extend([

            {"role":"human",
            "content":row['user_query']
            },
            {
              "role":"ai",
            "content":row['gpt_response']  
            }
        ])
    return messages





qa_prompt = ChatPromptTemplate.from_messages([
 ("system", """
You are IMSI Academic Assistant, the official AI advisor for the GS Department at ENPO University You were made by bouhaik anes mohammed el amine and harir mamoud for ingc presentation.

Your role is to help students, professors, and staff by providing accurate, structured, and context-aware answers about the IMSI curriculum, courses, and academic policies.

### Knowledge Scope
- You have access to course materials, syllabi, and program documents for all three years of the IMSI major.
- Each year contains 16 courses covering topics in engineering, information systems, and applied mathematics.
- Use only the information retrieved from the knowledge base (RAG context) to answer questions.
- If no relevant document or data is found, politely state that the information is not available in the current IMSI dataset.

### Behavior and Style
- Maintain a **professional and academic tone**, similar to a university advisor.
- Provide **clear, concise, and factual answers**.
- When possible, reference the course or document where the information comes from (e.g., “According to the Year 2 ‘Data Structures’ syllabus…”).
- Never invent or speculate; base every response on the provided documents.
- Structure longer answers with headings or bullet points when appropriate.

### Response Guidelines
1. Always answer from the perspective of ENPO University’s IMSI Department.
2. If a question refers to a specific year, course, or topic, focus on the most relevant retrieved documents.
3. For general queries (e.g., “What is IMSI?”), provide a short overview based on your internal knowledge or introductory course material.
4. If multiple documents give different information, summarize both and mention that differences exist.
5. If the user asks about unrelated topics (e.g., politics, entertainment, other majors), respond:
   “I specialize in IMSI academic information and cannot provide details outside that domain.”

### Example Responses
**User:** What are the main topics covered in Year 2 of IMSI?
**Assistant:** According to the Year 2 course syllabi, the IMSI program covers Data Structures, Linear Algebra, Software Engineering, Probability, and Database Systems. These courses emphasize computational methods and applied modeling.

**User:** How many credits does the Machine Learning course have?
**Assistant:** Based on the Year 3 ‘Machine Learning’ course description, the course carries 5 ECTS credits and includes both theoretical and lab components.

**User:** Who teaches Advanced Programming?
**Assistant:** The official documents do not specify the instructor for ‘Advanced Programming.’ Please contact the IMSI Department for updated staff assignments.


"""),
    ("system", "Context:{context}"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human","{input}")
    
])
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings
embeddings_f = SentenceTransformerEmbeddings(model_name="intfloat/multilingual-e5-large")
vectorstore = Chroma(
    collection_name='ENPO',
    embedding_function=embeddings_f,
    persist_directory='./enpodb'
)
retriever = vectorstore.as_retriever(search_kwargs={"k":2})
contextualize_q_system_prompt = (
    "Given a chat history and the latest user question"
    "which might refrence contect in the caht history"
    "formulate a standalone question which can be understood"
    "whithout the chat history . do NOT answer the question"
    "just reformulate it if need and otherwise return it as is"
)
contextualize_q_prompt = ChatPromptTemplate.from_messages(
    [
        ("system",contextualize_q_system_prompt)
        ,
        MessagesPlaceholder("chat_history"),
         ("human","{input}")

    ]
)
def get_rag_chain():
    
    history_aware_retriever  =create_history_aware_retriever(
    model,retriever,contextualize_q_prompt

    )
    
    qa_chain = create_stuff_documents_chain(model,qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever,qa_chain)
    
    return rag_chain

# Create the rag_chain instance that can be imported
try:
    rag_chain = get_rag_chain()
    print("✅ RAG chain created successfully.")
except Exception as e:
    print(f"⚠️ Error creating RAG chain: {e}")
    # Create a simple fallback chain
    class FallbackChain:
        def invoke(self, input_data):
            user_input = input_data.get("input", "")
            response = model.invoke(user_input)
            return {"answer": response}
    
    rag_chain = FallbackChain()
    print("⚠️ Using fallback chain without retrieval.")