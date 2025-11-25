---
title: Substack Semantic Search
emoji: 🔍
colorFrom: blue
colorTo: purple
sdk: streamlit
sdk_version: "1.31.0"
app_file: app.py
pinned: false
---

# 🔍 Semantic Search over Lindsay's Substack

A semantic search application that lets you explore my Substack articles using natural language queries. Instead of keyword matching, this app uses AI embeddings to find passages that are semantically similar to your question.

**🚀 [Try the Live Demo](https://huggingface.co/spaces/Lindsaygross/substack-semantic-search)**

## What This Does

This app provides intelligent search over my Substack writing:
- **Ask questions naturally** – e.g., "How do deepfakes impact trust online?"
- **Find relevant passages** – Get chunks from articles that answer your question
- **Discover connections** – Semantic similarity finds related ideas even without exact word matches
- **Link to full articles** – Click through to read the complete post on Substack

## How It Works

1. **Chunking**: Each article is split into ~800 character passages
2. **Embedding**: Passages are converted to vector representations using SentenceTransformers
3. **Vector Search**: Cosine similarity finds the most similar passages to your query
4. **Results**: See matching text with title, date, and link to the full article

## Required Data File

You need to provide a CSV file named `substack_posts.csv` in the project root with these columns:

| Column | Description |
|--------|-------------|
| `title` | Title of the post |
| `url` | Full URL to the Substack article |
| `date` | Publication date (e.g., "2025-01-15") |
| `text` | Full article body text |

**Example CSV structure:**
```csv
title,url,date,text
"My First Post","https://substack.com/@username/p/my-first-post","2025-01-15","This is the full article text..."
"Another Post","https://substack.com/@username/p/another-post","2025-01-20","More article content here..."
```

## Running Locally

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Installation

1. **Clone or download this repository**

2. **Create a virtual environment:**
   ```bash
   python3 -m venv venv
   ```

3. **Activate the virtual environment:**
   - On macOS/Linux:
     ```bash
     source venv/bin/activate
     ```
   - On Windows:
     ```bash
     venv\Scripts\activate
     ```

4. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

5. **Add your CSV file:**
   - Create `substack_posts.csv` in the project root
   - Include columns: `title`, `url`, `date`, `text`
   - Fill with your Substack article content

6. **Run the app:**
   ```bash
   streamlit run app.py
   ```

7. **Open in browser:**
   - Streamlit will automatically open http://localhost:8501
   - If not, navigate there manually

## Tech Stack

- **Streamlit**: Web UI framework
- **Sentence Transformers**: Embedding model (`all-MiniLM-L6-v2`)
- **scikit-learn**: Cosine similarity computation
- **Pandas**: CSV data loading
