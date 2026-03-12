from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import google.generativeai as genai
# Gemini API key
genai.configure(api_key="AIzaSyB7d-f3gOFge3lm8lf7CVZwxzjPswQ2IdA")

model = genai.GenerativeModel("models/gemini-3-flash-preview")
# embeddings model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# load pdf
def load_pdf(file_path):

    loader = PyPDFLoader(file_path)
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    docs = text_splitter.split_documents(documents)

    vectordb = Chroma.from_documents(
        docs,
        embedding=embeddings,
        persist_directory="vectorstore"
    )

    vectordb.persist()

    return "Document processed and stored in vector DB"


# ask question
def ask_question(query):

    vectordb = Chroma(
        persist_directory="vectorstore",
        embedding_function=embeddings
    )

    results = vectordb.similarity_search(query, k=3)

    context = "\n".join([doc.page_content for doc in results])

    prompt = f"""
    Use the context below to answer the question.

    Context:
    {context}

    Question:
    {query}
    """

    response = model.generate_content(prompt)

    return response.text