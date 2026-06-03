# ====================================================
# Projet 2 — Interface Streamlit avec upload PDF
# ====================================================
from dotenv import load_dotenv
import os
import tempfile
load_dotenv()

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from datetime import datetime

PERSIST_DIR = "./chroma_db"

# ====================================================
# Configuration page
# ====================================================
st.set_page_config(
    page_title="RAG Chat PDF",
    page_icon="📄",
    layout="wide"
)

st.title("RAG Chat — Posez vos questions sur vos PDFs")

# ====================================================
# Sidebar — Upload PDF
# ====================================================
with st.sidebar:
    st.header("Vos Documents")

    uploaded_files = st.file_uploader(
        "Uploadez vos PDFs",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:
        if st.button("📥 Indexer les documents", type="primary"):
            with st.spinner("⏳ Indexation en cours..."):
                splits = []
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=800,
                    chunk_overlap=100
                )

                for uploaded_file in uploaded_files:
                    # Sauvegarder temporairement
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=".pdf"
                    ) as tmp:
                        tmp.write(uploaded_file.read())
                        tmp_path = tmp.name

                    # Charger et découper
                    loader = PyPDFLoader(tmp_path)
                    docs = loader.load()

                    # Métadonnées enrichies
                    for doc in docs:
                        doc.metadata["source"] = uploaded_file.name
                        doc.metadata["date_indexation"] = datetime.now().strftime("%Y-%m-%d")
                        doc.metadata["categorie"] = "uploaded"

                    splits.extend(splitter.split_documents(docs))
                    os.unlink(tmp_path)

                # Indexation dans Chroma
                embeddings = MistralAIEmbeddings(model="mistral-embed")

                if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
                    vectorstore = Chroma(
                        persist_directory=PERSIST_DIR,
                        embedding_function=embeddings
                    )
                    vectorstore.add_documents(splits)
                else:
                    vectorstore = Chroma.from_documents(
                        documents=splits,
                        embedding=embeddings,
                        persist_directory=PERSIST_DIR
                    )

                st.session_state.vectorstore = vectorstore
                st.session_state.chain = build_chain(vectorstore)
                st.success(f"{len(splits)} chunks indexés !")

    st.divider()

    # Afficher les documents indexés
    if "vectorstore" in st.session_state:
        st.subheader("Base vectorielle")
        count = st.session_state.vectorstore._collection.count()
        st.metric("Chunks indexés", count)

        # Filtre par catégorie
        st.subheader("🔎 Filtre")
        categorie = st.selectbox(
            "Catégorie",
            ["Tous", "uploaded", "recherche"]
        )
        st.session_state.filtre = None if categorie == "Tous" else {"categorie": categorie}

        # Bouton reset
        if st.button("Vider la base", type="secondary"):
            import shutil
            if os.path.exists(PERSIST_DIR):
                shutil.rmtree(PERSIST_DIR)
            st.session_state.clear()
            st.rerun()

# ====================================================
# Fonction build_chain
# ====================================================
def build_chain(vectorstore):
    filtre = st.session_state.get("filtre", None)

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4, "filter": filtre}
    )

    prompt = ChatPromptTemplate.from_template(
        "Réponds en français à partir du contexte. Cite les sources.\n\n"
        "Contexte:\n{context}\n\nQuestion: {question}"
    )

    def format_docs(docs):
        return "\n\n".join(
            f"[{d.metadata.get('source', '?')} | "
            f"Page {d.metadata.get('page', '?')}]\n{d.page_content}"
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
# Zone de chat
# ====================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

# Afficher historique
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Vérifier si la base est prête
if "vectorstore" not in st.session_state:
    st.info("Uploadez vos PDFs dans la barre latérale pour commencer.")
else:
    if question := st.chat_input("Posez votre question..."):

        # Message utilisateur
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # Réponse
        with st.chat_message("assistant"):
            with st.spinner("Réflexion en cours..."):
                # Reconstruire la chaîne avec le filtre actuel
                chain = build_chain(st.session_state.vectorstore)
                response = chain.invoke(question)
            st.markdown(response)

        st.session_state.messages.append({
            "role": "assistant",
            "content": response
        })