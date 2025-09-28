from fastapi import FastAPI
from pydantic import BaseModel
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings

app = FastAPI()

# Define input schema
class QueryRequest(BaseModel):
    query: str

# Your notes data
notes = [
    "Meeting with John on project Alpha tomorrow at 10am",
    "Buy groceries: milk, eggs, and bread",
    "Book flight tickets to New York for next month",
    "Research vector databases for the new app",
    "Dentist appointment on Friday at 3pm",
    "Call Sarah about the marketing campaign",
    "Prepare slides for Monday’s presentation",
    "Finish reading AI research paper by Thursday",
    "Plan weekend hiking trip with friends",
    "Backup all work documents to the cloud"
]

# Initialize embeddings and vectorstore
embedding_model_name = "sentence-transformers/all-MiniLM-L6-v2"
embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)

vectorstore = Chroma.from_texts(texts=notes, embedding=embeddings, collection_name="notes")

retriever = vectorstore.as_retriever()

@app.get("/")
async def root():
    return {"message": "Hello, world!"}


@app.post("/chat")
async def chat(request: QueryRequest):
    query = request.query
    docs = retriever.get_relevant_documents(query)
    # Just return matched note texts joined
    answers = [doc.page_content for doc in docs]
    return {"answers": answers}



####   for output try this link
# http://localhost:8000/docs#/default/chat_chat_post
