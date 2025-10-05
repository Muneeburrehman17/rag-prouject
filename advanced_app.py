import streamlit as st
import os
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
from typing import List, Dict
import json
import time
from datetime import datetime
import re
from collections import Counter
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

# Page config
st.set_page_config(page_title="Advanced RAG System", page_icon="🚀", layout="wide")

class AdvancedRAGSystem:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.index = None
        self.documents = []
        self.embeddings = []
        self.metadata = []  # Document metadata
        self.search_history = []  # Search history
        self.doc_categories = {}  # Document categories
        
    def add_documents(self, docs: List[str], categories: List[str] = None):
        """Documents ko add karta hai with metadata"""
        if categories is None:
            categories = ['General'] * len(docs)
            
        for i, doc in enumerate(docs):
            self.documents.append(doc)
            self.metadata.append({
                'id': len(self.documents),
                'category': categories[i] if i < len(categories) else 'General',
                'timestamp': datetime.now().isoformat(),
                'word_count': len(doc.split()),
                'char_count': len(doc)
            })
            
        new_embeddings = self.model.encode(docs)
        
        if len(self.embeddings) == 0:
            self.embeddings = new_embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, new_embeddings])
        
        # FAISS index banata hai
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(self.embeddings.astype('float32'))
    
    def search(self, query: str, k: int = 3, category_filter: str = None) -> List[Dict]:
        """Advanced search with filtering"""
        if self.index is None:
            return []
        
        # Search history mein add karo
        self.search_history.append({
            'query': query,
            'timestamp': datetime.now().isoformat(),
            'results_count': 0
        })
        
        query_embedding = self.model.encode([query])
        scores, indices = self.index.search(query_embedding.astype('float32'), min(k*2, len(self.documents)))
        
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < len(self.documents):
                doc_meta = self.metadata[idx]
                
                # Category filter apply karo
                if category_filter and category_filter != 'All' and doc_meta['category'] != category_filter:
                    continue
                    
                results.append({
                    'document': self.documents[idx],
                    'score': float(score),
                    'rank': len(results) + 1,
                    'metadata': doc_meta,
                    'highlighted': self.highlight_keywords(self.documents[idx], query)
                })
                
                if len(results) >= k:
                    break
        
        # Update search history
        if self.search_history:
            self.search_history[-1]['results_count'] = len(results)
            
        return results
    
    def highlight_keywords(self, text: str, query: str) -> str:
        """Query keywords ko highlight karta hai"""
        words = query.lower().split()
        highlighted = text
        for word in words:
            if len(word) > 2:  # Only highlight words longer than 2 chars
                pattern = re.compile(re.escape(word), re.IGNORECASE)
                highlighted = pattern.sub(f'**{word}**', highlighted)
        return highlighted
    
    def get_categories(self) -> List[str]:
        """Available categories return karta hai"""
        return list(set([meta['category'] for meta in self.metadata]))
    
    def get_analytics(self) -> Dict:
        """System analytics return karta hai"""
        if not self.documents:
            return {}
            
        categories = [meta['category'] for meta in self.metadata]
        word_counts = [meta['word_count'] for meta in self.metadata]
        
        return {
            'total_docs': len(self.documents),
            'categories': dict(Counter(categories)),
            'avg_words': np.mean(word_counts),
            'total_searches': len(self.search_history),
            'recent_searches': self.search_history[-5:] if self.search_history else []
        }
    
    def generate_answer(self, query: str, context_docs: List[str]) -> str:
        """Context ke base par answer generate karta hai"""
        if not context_docs:
            return "Maaf kariye, is query ke liye koi relevant document nahi mila."
        
        # Simple extractive summarization
        combined_context = " ".join(context_docs[:3])  # Top 3 docs
        
        # Query keywords find karo
        query_words = set(query.lower().split())
        sentences = combined_context.split('.')
        
        # Most relevant sentences find karo
        relevant_sentences = []
        for sentence in sentences:
            sentence_words = set(sentence.lower().split())
            overlap = len(query_words.intersection(sentence_words))
            if overlap > 0:
                relevant_sentences.append((sentence.strip(), overlap))
        
        # Sort by relevance
        relevant_sentences.sort(key=lambda x: x[1], reverse=True)
        
        if relevant_sentences:
            answer = ". ".join([sent[0] for sent in relevant_sentences[:2]])
            return f"Aapke sawal ke mutabiq: {answer}"
        else:
            return "Context mein relevant information hai lekin direct answer nahi mil saka."

# Initialize Advanced RAG system
if 'advanced_rag' not in st.session_state:
    st.session_state.advanced_rag = AdvancedRAGSystem()

# Custom CSS
st.markdown("""
<style>
.metric-card {
    background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    padding: 1rem;
    border-radius: 10px;
    color: white;
    text-align: center;
}
.search-result {
    border-left: 4px solid #667eea;
    padding-left: 1rem;
    margin: 1rem 0;
}
</style>
""", unsafe_allow_html=True)

# Header
st.title("🚀 Advanced RAG System")
st.markdown("**Retrieval-Augmented Generation with Analytics & Smart Features**")
st.markdown("---")

# Sidebar - Advanced Document Management
with st.sidebar:
    st.header("📚 Document Management")
    
    # Category selection for new documents
    doc_category = st.selectbox("Document Category:", 
                               ["General", "Technology", "Science", "Business", "Education", "Health"])
    
    # Text input
    doc_input = st.text_area("Document add karein:", height=100)
    
    if st.button("📝 Add Document"):
        if doc_input.strip():
            st.session_state.advanced_rag.add_documents([doc_input.strip()], [doc_category])
            st.success(f"Document added to {doc_category}!")
            st.rerun()
    
    # File upload with category
    uploaded_file = st.file_uploader("File upload karein:", type=['txt', 'pdf'])
    if uploaded_file:
        content = uploaded_file.read().decode('utf-8')
        if st.button("📁 Upload File"):
            paragraphs = [p.strip() for p in content.split('\n\n') if p.strip()]
            categories = [doc_category] * len(paragraphs)
            st.session_state.advanced_rag.add_documents(paragraphs, categories)
            st.success(f"{len(paragraphs)} documents uploaded!")
            st.rerun()
    
    # Bulk sample data
    if st.button("🎯 Add Sample Data"):
        sample_data = [
            ("Python ek powerful programming language hai jo AI aur ML mein use hoti hai.", "Technology"),
            ("Machine Learning algorithms data se patterns seekhte hain.", "Technology"),
            ("Artificial Intelligence future ka technology hai.", "Technology"),
            ("Healthy diet aur exercise important hai.", "Health"),
            ("Business strategy planning zaroori hai success ke liye.", "Business"),
            ("Education system mein innovation ki zarurat hai.", "Education"),
            ("Climate change ek global issue hai.", "Science"),
            ("Renewable energy sources sustainable hain.", "Science")
        ]
        
        docs = [item[0] for item in sample_data]
        cats = [item[1] for item in sample_data]
        st.session_state.advanced_rag.add_documents(docs, cats)
        st.success("Sample data added!")
        st.rerun()

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.header("🔍 Smart Query Interface")
    
    # Advanced search options
    search_col1, search_col2 = st.columns([3, 1])
    
    with search_col1:
        query = st.text_input("Apna sawal yahan likhein:", 
                             placeholder="Machine learning kya hai?")
    
    with search_col2:
        categories = st.session_state.advanced_rag.get_categories()
        category_filter = st.selectbox("Category Filter:", 
                                     ["All"] + categories if categories else ["All"])
    
    # Search parameters
    search_params_col1, search_params_col2, search_params_col3 = st.columns(3)
    
    with search_params_col1:
        k = st.slider("Results:", 1, 10, 5)
    
    with search_params_col2:
        show_analytics = st.checkbox("Show Analytics", True)
    
    with search_params_col3:
        generate_answer = st.checkbox("Generate Answer", True)
    
    if st.button("🚀 Advanced Search", type="primary"):
        if query.strip():
            if len(st.session_state.advanced_rag.documents) == 0:
                st.warning("Pehle documents add karein!")
            else:
                with st.spinner("Searching..."):
                    results = st.session_state.advanced_rag.search(
                        query.strip(), k, 
                        category_filter if category_filter != "All" else None
                    )
                
                if results:
                    st.success(f"✅ {len(results)} relevant documents mile!")
                    
                    # Generate AI answer if requested
                    if generate_answer:
                        context_docs = [r['document'] for r in results]
                        ai_answer = st.session_state.advanced_rag.generate_answer(query, context_docs)
                        
                        st.markdown("### 🤖 AI Generated Answer")
                        st.info(ai_answer)
                        st.markdown("---")
                    
                    # Display results
                    st.markdown("### 📋 Search Results")
                    for result in results:
                        with st.expander(f"📄 Rank {result['rank']} - {result['metadata']['category']} (Score: {result['score']:.3f})"):
                            st.markdown(f"**Category:** {result['metadata']['category']}")
                            st.markdown(f"**Words:** {result['metadata']['word_count']}")
                            st.markdown(f"**Added:** {result['metadata']['timestamp'][:10]}")
                            st.markdown("**Content:**")
                            st.markdown(result['highlighted'])
                else:
                    st.info("Koi relevant document nahi mila.")
        else:
            st.warning("Query likhein!")

with col2:
    st.header("📊 Analytics Dashboard")
    
    analytics = st.session_state.advanced_rag.get_analytics()
    
    if analytics:
        # Key metrics
        st.metric("Total Documents", analytics['total_docs'])
        st.metric("Total Searches", analytics['total_searches'])
        st.metric("Avg Words/Doc", f"{analytics['avg_words']:.1f}")
        
        # Category distribution
        if analytics['categories']:
            st.subheader("📈 Category Distribution")
            cat_df = pd.DataFrame(list(analytics['categories'].items()), 
                                columns=['Category', 'Count'])
            fig = px.pie(cat_df, values='Count', names='Category', 
                        title="Documents by Category")
            st.plotly_chart(fig, use_container_width=True)
        
        # Recent searches
        if analytics['recent_searches']:
            st.subheader("🔍 Recent Searches")
            for search in analytics['recent_searches']:
                st.markdown(f"**{search['query']}** ({search['results_count']} results)")
    
    else:
        st.info("Analytics available after adding documents")

# Footer with advanced features info
st.markdown("---")
st.markdown("""
### 🌟 Advanced Features:
- **Smart Categorization**: Documents ko categories mein organize karein
- **Keyword Highlighting**: Query terms automatically highlight hote hain  
- **AI Answer Generation**: Context se automatic answers generate karta hai
- **Search Analytics**: Detailed metrics aur visualizations
- **Advanced Filtering**: Category-wise search filtering
- **Search History**: Previous searches track karta hai
""")