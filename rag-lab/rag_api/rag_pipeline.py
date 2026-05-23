import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')

FAISS_INDEX_PATH = os.getenv('FAISS_INDEX_PATH', './faiss_index')

embeddings = OpenAIEmbeddings(
    openai_api_key=OPENAI_API_KEY,
    model='text-embedding-3-small'
)

def build_faiss_index(doc_path: str = '/home/ubuntu/rag_api/docs/knowledge_base.txt'):
    '''Load documents, split into chunks, build FAISS index.'''

    # Step 1: Load raw text
    loader = TextLoader(doc_path)
    documents = loader.load()

    print(f'Loaded {len(documents)} document(s)')

    # Step 2: Split into overlapping chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
        separators=['\n\n', '\n', '.', ' ']
    )

    chunks = splitter.split_documents(documents)

    print(f'Created {len(chunks)} chunks')

    # Step 3: Create embeddings and FAISS index
    vector_store = FAISS.from_documents(chunks, embeddings)

    vector_store.save_local(FAISS_INDEX_PATH)

    print(f'FAISS index saved to {FAISS_INDEX_PATH}')

    return vector_store

def load_faiss_index():
    '''Load existing FAISS index from disk.'''

    if not os.path.exists(FAISS_INDEX_PATH):
        print('FAISS index not found. Building...')
        return build_faiss_index()

    return FAISS.load_local(
        FAISS_INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

def retrieve_context(question: str, k: int = 3) -> str:
    '''Retrieve top-k relevant chunks for a question.'''

    vector_store = load_faiss_index()

    docs = vector_store.similarity_search(question, k=k)

    context = '\n\n'.join([doc.page_content for doc in docs])

    return context

# --- Test ---
if __name__ == '__main__':
    build_faiss_index()

    ctx = retrieve_context('What is FastAPI?')

    print('Retrieved Context:\n', ctx)