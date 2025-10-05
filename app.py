import streamlit as st
import os
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
from typing import List, Dict
import openai

# Page config
st.set_page_config(page_title="RAG System", page_icon="🤖", layout="wide")

class RAGSystem:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.index = None
        self.documents = []
        self.embeddings = []
        
    def add_documents(self, docs: List[str]):
        """Documents ko add karta hai aur embeddings banata hai"""
        self.documents.extend(docs)
        new_embeddings = self.model.encode(docs)
        
        if len(self.embeddings) == 0:
            self.embeddings = new_embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, new_embeddings])
        
        # FAISS index banata hai
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(self.embeddings.astype('float32'))
    
    def search(self, query: str, k: int = 3) -> List[Dict]:
        """Query ke liye relevant documents search karta hai"""
        if self.index is None:
            return []
        
        query_embedding = self.model.encode([query])
        scores, indices = self.index.search(query_embedding.astype('float32'), k)
        
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < len(self.documents):
                results.append({
                    'document': self.documents[idx],
                    'score': float(score),
                    'rank': i + 1
                })
        return results

# Initialize RAG system
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = RAGSystem()

# Main UI
st.title("🤖 RAG System - Retrieval Augmented Generation")
st.markdown("---")

# Sidebar for document management
with st.sidebar:
    st.header("📚 Document Management")
    
    # Text input for documents
    doc_input = st.text_area("Document add karein:", height=100, placeholder="Yahan apna document text paste karein...")
    
    if st.button("Document Add Karein"):
        if doc_input.strip():
            st.session_state.rag_system.add_documents([doc_input.strip()])
            st.success("Document successfully add ho gaya!")
            st.rerun()
    
    # File upload
    uploaded_file = st.file_uploader("Ya file upload karein:", type=['txt'])
    if uploaded_file:
        content = uploaded_file.read().decode('utf-8')
        if st.button("File se Documents Add Karein"):
            # File ko paragraphs mein split karta hai
            paragraphs = [p.strip() for p in content.split('\n\n') if p.strip()]
            st.session_state.rag_system.add_documents(paragraphs)
            st.success(f"{len(paragraphs)} documents add ho gaye!")
            st.rerun()
    
    # Sample documents
    if st.button("Sample Documents Add Karein"):
        sample_docs = [
            "Python ek high-level programming language hai jo simple aur readable syntax ke liye famous hai.",
            "Machine Learning artificial intelligence ka ek subset hai jo computers ko data se learn karne ki ability deta hai.",
            "Streamlit ek open-source Python library hai jo data science applications banane ke liye use hoti hai.",
            "RAG (Retrieval-Augmented Generation) ek technique hai jo information retrieval aur text generation ko combine karti hai.",
            "Natural Language Processing (NLP) computers ko human language samjhane aur process karne ki field hai."
        ]
        st.session_state.rag_system.add_documents(sample_docs)
        st.success("Sample documents add ho gaye!")
        st.rerun()

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.header("🔍 Query Interface")
    
    # Query input
    query = st.text_input("Apna sawal yahan likhein:", placeholder="Kya aap Python ke baare mein bata sakte hain?")
    
    # Search parameters
    k = st.slider("Kitne documents retrieve karein:", 1, 10, 3)
    
    if st.button("Search Karein", type="primary"):
        if query.strip():
            if len(st.session_state.rag_system.documents) == 0:
                st.warning("Pehle kuch documents add karein!")
            else:
                results = st.session_state.rag_system.search(query.strip(), k)
                
                if results:
                    st.success(f"✅ {len(results)} relevant documents mile!")
                    
                    for result in results:
                        with st.expander(f"📄 Document {result['rank']} (Score: {result['score']:.3f})"):
                            st.write(result['document'])
                else:
                    st.info("Koi relevant document nahi mila.")
        else:
            st.warning("Query likhein!")

with col2:
    st.header("📊 System Stats")
    
    # Display stats
    total_docs = len(st.session_state.rag_system.documents)
    st.metric("Total Documents", total_docs)
    
    if total_docs > 0:
        avg_length = np.mean([len(doc.split()) for doc in st.session_state.rag_system.documents])
        st.metric("Avg Words per Doc", f"{avg_length:.1f}")
    
    # Display recent documents
    if total_docs > 0:
        st.subheader("📝 Recent Documents")
        for i, doc in enumerate(st.session_state.rag_system.documents[-3:]):
            with st.expander(f"Doc {total_docs - len(st.session_state.rag_system.documents) + i + 1}"):
                st.write(doc[:100] + "..." if len(doc) > 100 else doc)

# Footer
st.markdown("---")
st.markdown("💡 **Tip:** Pehle documents add karein, phir query kar ke relevant information retrieve karein!")