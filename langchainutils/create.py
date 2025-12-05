import os
import glob
import pickle
import gc
import multiprocessing
from typing import List
from langchain_community.document_loaders import (
    PyPDFLoader,
    UnstructuredPowerPointLoader,
    Docx2txtLoader
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Prevent tokenizer and multiprocessing conflicts
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ============================================
#  1. Helper: Safe load with timeout
# ============================================
def load_with_timeout(loader, timeout=30):
    """Run loader.load() safely with a timeout in seconds."""
    def target(q):
        try:
            docs = loader.load()
            q.put(docs)
        except Exception as e:
            q.put(e)

    q = multiprocessing.Queue()
    p = multiprocessing.Process(target=target, args=(q,))
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.terminate()
        raise TimeoutError("⏱️ Loading took too long")
    if q.empty():
        return []
    result = q.get()
    if isinstance(result, Exception):
        raise result
    return result


# ============================================
#  2. Single-file loader (safe)
# ============================================
def load_file(filepath: str) -> List[Document]:
    """Safely load a single document depending on its type."""
    try:
        # Normalize path for cross-platform compatibility
        filepath = filepath.replace("\\", "/")

        # Skip huge files
        if os.path.getsize(filepath) > 30_000_000:  # 30 MB
            print(f"⏩ Skipping large file: {os.path.basename(filepath)}")
            return []

        if filepath.endswith(".pdf"):
            loader = PyPDFLoader(filepath)
        elif filepath.endswith(".pptx"):
            loader = UnstructuredPowerPointLoader(filepath)
        elif filepath.endswith(".docx"):
            loader = Docx2txtLoader(filepath)
        else:
            return []

        # Run with timeout
        docs = load_with_timeout(loader, timeout=30)
        del loader
        gc.collect()
        return docs

    except Exception as e:
        print(f"⚠️ Error loading {filepath}: {e}")
        return []


# ============================================
#  3. Batch loader with caching
# ============================================
def load_docs_in_batches(base_folder: str, batch_size=50, cache_folder="./imsi_cache"):
    """Loads documents in batches with caching to avoid freezes or memory overflow."""
    os.makedirs(cache_folder, exist_ok=True)

    # Find supported files
    file_patterns = ("**/*.pdf", "**/*.pptx", "**/*.docx")
    files = []
    for pattern in file_patterns:
        files.extend(glob.glob(os.path.join(base_folder, pattern), recursive=True))

    files = [f.replace("\\", "/") for f in files]
    print(f"📂 Found {len(files)} total files in {base_folder}")

    # Process in batches
    for i in range(0, len(files), batch_size):
        batch_index = i // batch_size
        cache_path = os.path.join(cache_folder, f"batch_{batch_index}.pkl")

        # Skip if already cached
        if os.path.exists(cache_path):
            print(f"✅ Batch {batch_index} already exists, skipping.")
            continue

        batch_files = files[i:i + batch_size]
        batch_docs = []
        print(f"\n🚀 Processing batch {batch_index} ({len(batch_files)} files)...")

        for file in batch_files:
            print(f"Processing file: {file}")
            docs = load_file(file)
            batch_docs.extend(docs)
            print(f"   📄 Loaded: {os.path.basename(file)} ({len(docs)} docs)")

        # Save cache
        with open(cache_path, "wb") as f_out:
            pickle.dump(batch_docs, f_out)
        print(f"💾 Saved batch {batch_index} with {len(batch_docs)} documents.")

        del batch_docs
        gc.collect()

    print("\n🎯 All batches processed and cached successfully.")


# ============================================
#  4. Combine cached batches
# ============================================
def combine_cached_batches(cache_folder="./imsi_cache") -> List[Document]:
    """Combine all cached batches into one list of documents."""
    all_docs = []
    batch_files = sorted(glob.glob(os.path.join(cache_folder, "batch_*.pkl")))

    print(f"📦 Combining {len(batch_files)} cached batches...")
    for batch_file in batch_files:
        with open(batch_file, "rb") as f:
            batch_docs = pickle.load(f)
            all_docs.extend(batch_docs)
        print(f"   ✅ Loaded {len(batch_docs)} docs from {os.path.basename(batch_file)}")
        del batch_docs
        gc.collect()

    print(f"🎉 Total combined documents: {len(all_docs)}")
    return all_docs


# ============================================
#  5. Example usage
# ============================================
if __name__ == "__main__":
    base_folder = "./IMSI/"
    cache_folder = "./imsi_cache"

    # Step 1: Load & cache in batches
    load_docs_in_batches(base_folder, batch_size=20, cache_folder=cache_folder)

    # Step 2: Combine all cached results
    documents = combine_cached_batches(cache_folder)
    print(f"✅ Final total documents loaded: {len(documents)}")

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama.llms import OllamaLLM
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage,SystemMessage
from langchain_chroma import Chroma
text_spliter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", " ", ""]
)
splits = text_spliter.split_documents(documents)
from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings
embeddings_f = SentenceTransformerEmbeddings(model_name="intfloat/multilingual-e5-large")
embeddings  = embeddings_f.embed_documents([
    split.page_content for split in splits
])
collection_name = 'ENPO'
vectorstore = Chroma.from_documents(collection_name=collection_name,documents=splits,embedding=embeddings_f,persist_directory='./enpodb')
#