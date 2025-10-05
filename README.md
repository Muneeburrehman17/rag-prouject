# RAG System - Streamlit Application

Ye ek complete RAG (Retrieval-Augmented Generation) system hai jo Streamlit mein banaya gaya hai.

## Features

- 📚 Documents add kar sakte hain (text ya file upload)
- 🔍 Semantic search using sentence transformers
- 📊 Real-time stats aur metrics
- 🎯 User-friendly interface

## Installation

1. Dependencies install karein:
```bash
pip install -r requirements.txt
```

2. Application run karein:
```bash
streamlit run app.py
```

## Usage

1. Sidebar se documents add karein
2. Query box mein apna sawal likhein
3. Search button dabayein
4. Relevant documents dekhen

## Technical Details

- **Embedding Model**: all-MiniLM-L6-v2
- **Vector Database**: FAISS
- **Framework**: Streamlit
- **Language**: Python