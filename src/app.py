import streamlit as st
import os
import datetime
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from typing import List
import re

# Fallback imports or implementations
try:
    from langchain_community.retrievers import BM25Retriever
except ImportError:
    st.error("BM25Retriever not found. Please install langchain-community.")
    BM25Retriever = None

try:
    from langchain.retrievers import EnsembleRetriever
except ImportError:
    # Minimal implementation of EnsembleRetriever
    class EnsembleRetriever(BaseRetriever):
        retrievers: List[BaseRetriever]
        weights: List[float]

        def _get_relevant_documents(
            self, query: str, *, run_manager: CallbackManagerForRetrieverRun
        ) -> List[Document]:
            # Simple weighted RRF or similar
            # Here just simple combination for demo
            all_docs = {}
            for i, retriever in enumerate(self.retrievers):
                docs = retriever.invoke(query)
                weight = self.weights[i] if self.weights else 1.0
                for rank, doc in enumerate(docs):
                    # Simple scoring: weight * (1 / (rank + 1))
                    score = weight * (1.0 / (rank + 1))
                    if doc.page_content in all_docs:
                        all_docs[doc.page_content]["score"] += score
                    else:
                        all_docs[doc.page_content] = {"doc": doc, "score": score}
            
            # Sort by score
            sorted_docs = sorted(all_docs.values(), key=lambda x: x["score"], reverse=True)
            return [item["doc"] for item in sorted_docs]

try:
    from langchain.retrievers import MultiQueryRetriever
except ImportError:
    # Minimal implementation matches usage in app.py logic
    # Actually app.py uses `MultiQueryRetriever.from_llm`
    class MultiQueryRetriever(BaseRetriever):
        retriever: BaseRetriever
        llm: ChatOpenAI
        
        @classmethod
        def from_llm(cls, retriever, llm):
            return cls(retriever=retriever, llm=llm)

        def _get_relevant_documents(
            self, query: str, *, run_manager: CallbackManagerForRetrieverRun
        ) -> List[Document]:
            # Logic is handled inside the app.py tab 5 "Multi-Query" block manually mostly
            # But if user calls this, we should implement it.
            # Simple implementation:
            return self.retriever.invoke(query) # Placeholder as logic is customized in app


# Load environment variables
load_dotenv()

# Streamlit Config
st.set_page_config(page_title="RAG Practice: LangChain & Streamlit", layout="wide")
st.title("🧩 RAG Practice: LangChain & Streamlit")

# Sidebar - Settings & Mode
st.sidebar.header("Settings")
mode = st.sidebar.radio("Mode", ["Basic RAG", "Advanced RAG"], help="Select the complexity level of the RAG pipeline.")
openai_api_key = st.sidebar.text_input("OpenAI API Key", type="password")
if openai_api_key:
    os.environ["OPENAI_API_KEY"] = openai_api_key

st.markdown(f"""
**Current Mode: {mode}**
このアプリは、RAG (Retrieval-Augmented Generation) の各工程を視覚的に学ぶための練習用ツールです。
各ステップの実行結果は `output/` フォルダにタイムスタンプ付きで自動保存されます。
""")

# Global State for Steps
if "documents" not in st.session_state:
    st.session_state.documents = []
if "cleaned_documents" not in st.session_state:
    st.session_state.cleaned_documents = []
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "bm25_retriever" not in st.session_state:
    st.session_state.bm25_retriever = None

# Define paths
DB_PATH = "chroma_db"
OUTPUT_FOLDER = "output"

# Ensure output directory exists
if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)

def save_output(step_name, content, extension="txt"):
    """Saves content to output folder with timestamp."""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_{step_name}.{extension}"
    filepath = os.path.join(OUTPUT_FOLDER, filename)
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        st.toast(f"Saved log: {filename}", icon="✅")
    except Exception as e:
        st.error(f"Failed to save log: {e}")

# Tabs
tabs = st.tabs([
    "📂 1. Load", 
    "🧹 2. Transform", 
    "✂️ 3. Chunk", 
    "💾 4. Vector DB", 
    "🔍 5. Retrieve", 
    "🤖 6. Generate"
])

tab1, tab2, tab3, tab4, tab5, tab6 = tabs

# --- Tab 1: Load Data ---
with tab1:
    st.header("Step 1: ドキュメントの読み込み (Load)")
    st.write("テキストファイル (.txt, .md) をアップロードして読み込みます。")
    
    uploaded_files = st.file_uploader(
        "Choose files", 
        type=['txt', 'md'], 
        accept_multiple_files=True
    )
    
    if st.button("Load Data"):
        if not uploaded_files:
            st.warning("Please upload at least one file.")
        else:
            loaded_docs = []
            for uploaded_file in uploaded_files:
                string_data = uploaded_file.read().decode("utf-8")
                doc = Document(
                    page_content=string_data,
                    metadata={"source": uploaded_file.name}
                )
                loaded_docs.append(doc)
            
            st.session_state.documents = loaded_docs
            st.success(f"Loaded {len(loaded_docs)} document(s).")
            save_output("load", f"Mode: {mode}\nLoaded {len(loaded_docs)} files.\nFiles: {[d.metadata['source'] for d in loaded_docs]}")

    if st.session_state.documents:
        st.subheader("Raw Content Preview")
        for i, doc in enumerate(st.session_state.documents[:3]):
             with st.expander(f"File: {doc.metadata['source']}"):
                st.text_area(f"Content-{i}", doc.page_content, height=150)
        if len(st.session_state.documents) > 3:
            st.info(f"...and {len(st.session_state.documents) - 3} more files.")

# --- Tab 2: Transform Data ---
with tab2:
    st.header("Step 2: ドキュメントの整形 (Transform)")
    st.write("テキストデータのクリーニングやメタデータの整備を行います。")
    
    if st.button("Transform Data"):
        if not st.session_state.documents:
            st.warning("Please load data first in Step 1.")
        else:
            transformed_docs = []
            log_content = f"Mode: {mode}\n"
            for doc in st.session_state.documents:
                raw_text = doc.page_content
                cleaned_text = raw_text.strip()
                if cleaned_text:
                    new_doc = Document(
                        page_content=cleaned_text,
                        metadata=doc.metadata
                    )
                    transformed_docs.append(new_doc)
                    log_content += f"File: {new_doc.metadata['source']}\nMetadata: {new_doc.metadata}\nContent:\n{new_doc.page_content}\n{'-'*40}\n"
            
            st.session_state.cleaned_documents = transformed_docs
            st.success(f"Transformed into {len(transformed_docs)} structured documents.")
            save_output("transform", log_content)
    
    if st.session_state.cleaned_documents:
        st.subheader("Transformation Result")
        for idx, doc in enumerate(st.session_state.cleaned_documents):
             with st.expander(f"📄: {doc.metadata['source']}"):
                st.info(f"Metadata: {doc.metadata}")
                st.text(doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content)

# --- Tab 3: Chunking ---
with tab3:
    st.header("Step 3: チャンク分割 (Chunking)")
    st.write("LLMのコンテキストウィンドウに合わせて、テキストを小さなチャンクに分割します。")
    
    chunk_size = st.slider("Chunk Size", 50, 2000, 500)
    chunk_overlap = st.slider("Chunk Overlap", 0, 200, 50)
    
    if st.button("Split into Chunks"):
        if not st.session_state.cleaned_documents:
            st.warning("Please transform data first in Step 2.")
        else:
            splitter = CharacterTextSplitter(
                separator="\n",
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                length_function=len
            )
            chunks = splitter.split_documents(st.session_state.cleaned_documents)
            st.session_state.chunks = chunks
            st.success(f"Created {len(chunks)} chunks.")
            
            log_content = f"Mode: {mode}\nTotal Chunks: {len(chunks)}\nChunk Size: {chunk_size}, Overlap: {chunk_overlap}\n\n"
            for i, chunk in enumerate(chunks):
                log_content += f"Chunk {i+1} Source: {chunk.metadata.get('source', 'Unknown')}\nContent:\n{chunk.page_content}\n{'-'*40}\n"
            save_output("chunk", log_content)

    if st.session_state.chunks:
        st.subheader("Chunks Visualization")
        for i, chunk in enumerate(st.session_state.chunks):
            with st.expander(f"Chunk {i+1} (Source: {chunk.metadata.get('source', 'Unknown')})"):
                st.code(chunk.page_content)

# --- Tab 4: Vector DB ---
with tab4:
    st.header("Step 4: Vector DB & Indexing")
    st.write("ChromaDBを使用してチャンクをベクトル化し、保存します。")
    if mode == "Advanced RAG":
        st.write("**Advanced Mode**: BM25 (Keyword Search) 用のインデックスも同時に作成します。")
    
    if st.button("Create/Update Indexes"):
        if not st.session_state.chunks:
            st.warning("Please create chunks first in Step 3.")
        elif not os.environ.get("OPENAI_API_KEY"):
             st.error("Please set your OpenAI API Key in the sidebar.")
        else:
            with st.spinner("Embedding and Indexing..."):
                embedding_function = OpenAIEmbeddings(model="text-embedding-3-small")
                
                # 1. Chroma Vector Store
                vector_store = Chroma.from_documents(
                    documents=st.session_state.chunks,
                    embedding=embedding_function,
                    persist_directory=DB_PATH
                )
                st.session_state.vector_store = vector_store
                st.success("Vector Store (Chroma) created!")
                
                # 2. BM25 Retriever (Available in Advanced Mode)
                # Ensure we handle all chunks
                if mode == "Advanced RAG" or True: # Create anyway for flexibility
                    bm25_retriever = BM25Retriever.from_documents(st.session_state.chunks)
                    st.session_state.bm25_retriever = bm25_retriever
                    if mode == "Advanced RAG":
                         st.success("Keyword Index (BM25) created!")

                log_content = f"Mode: {mode}\nDate: {datetime.datetime.now()}\nVector DB Created.\nCollection: {vector_store._collection.name}\nChunks: {len(st.session_state.chunks)}"
                save_output("vectordb", log_content)

# --- Tab 5: Retrieve ---
with tab5:
    st.header("Step 5: 検索 (Retriever)")
    
    query = st.text_input("Search Query", "ここに検索したい内容を入力してください")
    k = st.slider("Top K", 1, 10, 3)
    
    # Mode-specific Retriever settings
    retriever_type = "Vector Only" # Default
    if mode == "Advanced RAG":
        st.subheader("Advanced Search Strategy")
        retriever_type = st.radio(
            "Search Strategy", 
            ["Vector Only", "Hybrid (Vector + BM25)", "Multi-Query", "HyDE"],
            help="Choose the retrieval strategy."
        )
    
    if st.button("Search"):
        if not st.session_state.vector_store:
            st.warning("Please create DB first in Step 4.")
        else:
            final_results = []
            log_content = f"Mode: {mode}\nStrategy: {retriever_type}\nQuery: {query}\nTop K: {k}\n\n"
            
            with st.spinner(f"Searching using {retriever_type}..."):
                base_retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": k})
                
                if retriever_type == "Vector Only":
                    final_results = base_retriever.invoke(query)
                    
                elif retriever_type == "Hybrid (Vector + BM25)":
                    if not st.session_state.bm25_retriever:
                         st.error("BM25 Index not found. Please recreate DB in Step 4.")
                    else:
                        bm25_retriever = st.session_state.bm25_retriever
                        bm25_retriever.k = k # Adjust k
                        ensemble_retriever = EnsembleRetriever(
                            retrievers=[bm25_retriever, base_retriever],
                            weights=[0.5, 0.5] # Equal weight
                        )
                        final_results = ensemble_retriever.invoke(query)
                
                elif retriever_type == "Multi-Query":
                    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
                    retriever_from_llm = MultiQueryRetriever.from_llm(
                        retriever=base_retriever, llm=llm
                    )
                    # Hack to get generated queries for visualization
                    # MultiQueryRetriever logs to a logger, but catching it here is hard without custom callback
                    # We will rely on standard output for now or rebuild logic manually if requested.
                    # Simple manual implementation for visualization:
                    
                    mq_prompt = ChatPromptTemplate.from_template(
                        "You are an AI language model assistant. Your task is to generate 3 different versions of the given user question to retrieve relevant documents from a vector database. By generating multiple perspectives on the user question, your goal is to help the user overcome some of the limitations of the distance-based similarity search. Provide these alternative questions separated by newlines.\nOriginal question: {question}"
                    )
                    chain = mq_prompt | llm | StrOutputParser()
                    generated_queries = chain.invoke({"question": query}).split("\n")
                    st.info(f"Generated Queries:\n" + "\n".join([f"- {q}" for q in generated_queries]))
                    log_content += f"Generated Queries: {generated_queries}\n"
                    
                    # Retrieve for each
                    unique_docs = {}
                    for q in generated_queries + [query]:
                        try:
                            docs = base_retriever.invoke(q)
                            for d in docs:
                                unique_docs[d.page_content] = d # Simple dedup by content
                        except: pass
                    final_results = list(unique_docs.values())[:k] # Limit to k (approx)
                
                elif retriever_type == "HyDE":
                    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
                    # 1. Generate Hypothetical Answer
                    hyde_prompt = ChatPromptTemplate.from_template(
                        "Please write a passage to answer the question strictly. \nQuestion: {question}\nPassage:"
                    )
                    hyde_chain = hyde_prompt | llm | StrOutputParser()
                    hypothetical_answer = hyde_chain.invoke({"question": query})
                    st.info(f"Hypothetical Answer:\n{hypothetical_answer}")
                    log_content += f"Hypothetical Answer: {hypothetical_answer}\n"
                    
                    # 2. Retrieve using the answer
                    final_results = base_retriever.invoke(hypothetical_answer)

            st.session_state.retrieved_docs = final_results
            st.session_state.retrieval_strategy = retriever_type # Save strategy
            st.subheader(f"Top Results ({len(final_results)})")
            
            log_content += "Results:\n"
            for i, doc in enumerate(final_results):
                with st.expander(f"Result {i+1} - {doc.metadata.get('source', 'Unknown')}"):
                     st.write(doc.page_content)
                log_content += f"Rank {i+1} Source: {doc.metadata.get('source')}\nContent:\n{doc.page_content}\n{'-'*40}\n"
            
            save_output("retrieve", log_content)

# --- Tab 6: Generate ---
with tab6:
    st.header("Step 6: 回答生成 (Generation)")
    st.write("検索されたコンテキストを元に、LLMが回答を生成します。")
    
    model_name = st.selectbox("Model", ["Cheapest (gpt-4o-mini)", "gpt-3.5-turbo"], index=0)
    
    if st.button("Generate Answer"):
        if "retrieved_docs" not in st.session_state or not st.session_state.retrieved_docs:
             st.warning("Please search for documents first in Step 5.")
        else:
            api_model_name = "gpt-4o-mini" if "gpt-4o-mini" in model_name else "gpt-3.5-turbo"
            llm = ChatOpenAI(model=api_model_name, temperature=0)
            
            strategy_name = st.session_state.get("retrieval_strategy", "Unknown")
            st.info(f"Using Context from Strategy: **{strategy_name}**")
            
            context_text = "\n\n".join([d.page_content for d in st.session_state.retrieved_docs])
            prompt_text = f"以下のコンテキスト情報を元に、ユーザーの質問に答えてください。\n\n[Context]\n{context_text}\n\n[Question]\n{query}"
            
            st.subheader("Prompt")
            st.text_area("Constructed Prompt", prompt_text, height=150)
            
            with st.spinner("Generating..."):
                response = llm.invoke(prompt_text)
                st.subheader("AI Response")
                st.markdown(response.content)
                
                log_content = f"Mode: {mode}\nModel: {api_model_name}\nPrompt:\n{prompt_text}\n\nAI Response:\n{response.content}"
                save_output("generate", log_content, "md")
