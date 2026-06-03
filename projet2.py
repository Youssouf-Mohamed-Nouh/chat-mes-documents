# ====================================================
# Projet 2 — RAG avec ChromaDB
# Indexation incrémentale + métadonnées + filtres
# ====================================================
from dotenv import load_dotenv
import os
load_dotenv()

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import chromadb
from datetime import datetime

PERSIST_DIR = "./chroma_db"
PDFS_DIR = "./pdfs"

# ====================================================
# 1. Chargement + métadonnées
# ====================================================
def load_documents():
    loader = PyPDFDirectoryLoader(PDFS_DIR)
    docs = loader.load()

    # Ajout de métadonnées enrichies
    for doc in docs:
        doc.metadata["date_indexation"] = datetime.now().strftime("%Y-%m-%d")
        doc.metadata["categorie"] = "recherche"  # personnalisable
        doc.metadata["langue"] = "fr"

    print(f"{len(docs)} pages chargées")
    return docs

# ====================================================
# 2. Découpage
# ====================================================
def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )
    splits = splitter.split_documents(docs)
    print(f"{len(splits)} chunks créés")
    return splits

# ====================================================
# 3. Indexation incrémentale
# ====================================================
def get_or_create_vectorstore(splits=None):
    embeddings = MistralAIEmbeddings(model="mistral-embed")

    # Si la base existe déjà, on la réutilise
    if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
        print("Base existante trouvée — chargement sans réindexation")
        vectorstore = Chroma(
            persist_directory=PERSIST_DIR,
            embedding_function=embeddings
        )
        # Indexation incrémentale si nouveaux documents
        if splits:
            existing_ids = vectorstore.get()["ids"]
            print(f"Documents déjà indexés : {len(existing_ids)}")
            vectorstore.add_documents(splits)
            print(f"{len(splits)} nouveaux chunks ajoutés")
    else:
        print("Création d'une nouvelle base vectorielle...")
        vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
            persist_directory=PERSIST_DIR
        )
        print("Base vectorielle créée")

    return vectorstore

# ====================================================
# 4. Recherche avec filtres
# ====================================================
def search_with_filter(vectorstore, question, filter_dict=None):
    print(f"\nRecherche : {question}")
    if filter_dict:
        print(f"Filtre appliqué : {filter_dict}")

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": 4,
            "filter": filter_dict  # filtre sur métadonnées
        }
    )
    return retriever

# ====================================================
# 5. Chaîne RAG
# ====================================================
def build_chain(retriever):
    prompt = ChatPromptTemplate.from_template(
        "Réponds en français à partir du contexte. Cite les sources.\n\n"
        "Contexte:\n{context}\n\nQuestion: {question}"
    )

    def format_docs(docs):
        return "\n\n".join(
            f"[Source: {d.metadata.get('source', 'inconnue')} | "
            f"Page: {d.metadata.get('page', '?')} | "
            f"Catégorie: {d.metadata.get('categorie', '?')}]\n"
            f"{d.page_content}"
            for d in docs
        )

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | ChatMistralAI(model="mistral-small-latest")
        | StrOutputParser()
    )
    return chain

# ====================================================
# 6. Main
# ====================================================
if __name__ == "__main__":

    # Chargement et indexation
    docs = load_documents()
    splits = split_documents(docs)
    vectorstore = get_or_create_vectorstore(splits)

    print(f"\nTotal chunks dans la base : {vectorstore._collection.count()}")

    # ── Test 1 : question simple ──
    print("\n" + "="*50)
    print("TEST 1 — Question simple")
    print("="*50)
    retriever = search_with_filter(vectorstore, "Résume les conclusions principales")
    chain = build_chain(retriever)
    print(chain.invoke("Résume les conclusions principales"))