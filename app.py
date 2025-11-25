"""
Semantic Search over Substack Articles
Uses sentence-transformers and ChromaDB for vector search
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import streamlit as st
import pandas as pd
from sentence_transformers import SentenceTransformer
import chromadb
from typing import List, Dict


# ============================================================================
# Data Loading
# ============================================================================

@st.cache_data
def load_substack_csv(path: str = "substack_posts.csv") -> pd.DataFrame:
    """
    Load the Substack posts CSV file.

    Args:
        path: Path to the CSV file

    Returns:
        DataFrame with columns: title, url, date, text
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"CSV file not found at {path}. Please create a CSV file with columns: "
            "title, url, date, text"
        )

    df = pd.read_csv(path)

    # Ensure required columns exist
    required_cols = ["title", "url", "date", "text"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Fill missing values
    df["title"] = df["title"].fillna("Untitled")
    df["url"] = df["url"].fillna("")
    df["date"] = df["date"].fillna("Unknown date")
    df["text"] = df["text"].fillna("")

    return df


# ============================================================================
# Text Chunking
# ============================================================================

def chunk_text(text: str, max_chars: int = 800) -> List[str]:
    """
    Chunk text into smaller passages by grouping paragraphs.

    Args:
        text: The full article text
        max_chars: Maximum characters per chunk

    Returns:
        List of text chunks
    """
    if not text or not text.strip():
        return []

    # Split on double newlines (paragraphs) or single newlines as fallback
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        paragraphs = [p.strip() for p in text.split("\n") if p.strip()]

    chunks = []
    current_chunk = []
    current_length = 0

    for para in paragraphs:
        para_length = len(para)

        # If a single paragraph exceeds max_chars, split it
        if para_length > max_chars:
            # Save current chunk if it exists
            if current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_length = 0

            # Split long paragraph into sentences (rough split on periods)
            sentences = [s.strip() + "." for s in para.split(". ") if s.strip()]
            temp_chunk = []
            temp_length = 0

            for sent in sentences:
                if temp_length + len(sent) > max_chars and temp_chunk:
                    chunks.append(" ".join(temp_chunk))
                    temp_chunk = [sent]
                    temp_length = len(sent)
                else:
                    temp_chunk.append(sent)
                    temp_length += len(sent)

            if temp_chunk:
                chunks.append(" ".join(temp_chunk))

        # If adding this paragraph would exceed limit, save current chunk
        elif current_length + para_length > max_chars and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = [para]
            current_length = para_length

        # Otherwise, add paragraph to current chunk
        else:
            current_chunk.append(para)
            current_length += para_length + 1  # +1 for space

    # Add final chunk
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return [c for c in chunks if c.strip()]


@st.cache_data
def build_documents() -> List[Dict[str, str]]:
    """
    Build list of document chunks with metadata.

    Returns:
        List of dicts with keys: id, title, url, date, chunk
    """
    df = load_substack_csv()

    documents = []

    for idx, row in df.iterrows():
        title = row["title"]
        url = row["url"]
        date = row["date"]
        text = row["text"]

        # Chunk the article
        chunks = chunk_text(text)

        # Create document entry for each chunk
        for chunk_idx, chunk in enumerate(chunks):
            doc = {
                "id": f"{title}_{chunk_idx}",
                "title": title,
                "url": url,
                "date": date,
                "chunk": chunk
            }
            documents.append(doc)

    return documents


# ============================================================================
# Embedding Model and Vector Store
# ============================================================================

@st.cache_resource
def load_model() -> SentenceTransformer:
    """Load the sentence transformer model."""
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def build_vector_store(_model: SentenceTransformer):
    """
    Build ChromaDB vector store with embedded documents.

    Args:
        _model: SentenceTransformer model (underscore prefix to avoid hashing)

    Returns:
        Dictionary with embeddings and metadata for manual search
    """
    # Load documents
    docs = build_documents()

    if not docs:
        raise ValueError("No documents found. Please check your CSV file.")

    # Extract data
    ids = [doc["id"] for doc in docs]
    documents = [doc["chunk"] for doc in docs]
    metadatas = [
        {
            "title": doc["title"],
            "url": doc["url"],
            "date": doc["date"]
        }
        for doc in docs
    ]

    # Generate embeddings
    with st.spinner("Generating embeddings... (this happens once)"):
        embeddings = _model.encode(documents, show_progress_bar=False)

    # Return everything as a dictionary (no ChromaDB issues)
    return {
        "ids": ids,
        "documents": documents,
        "metadatas": metadatas,
        "embeddings": embeddings
    }


# ============================================================================
# Search Function
# ============================================================================

def search(query: str, vector_store: dict, model: SentenceTransformer, top_k: int = 5):
    """
    Search for similar chunks using semantic similarity.

    Args:
        query: User's search query
        vector_store: Dictionary with embeddings and metadata
        model: SentenceTransformer model
        top_k: Number of results to return

    Returns:
        Dictionary with search results
    """
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity

    # Embed the query
    query_embedding = model.encode([query])

    # Compute cosine similarity
    similarities = cosine_similarity(query_embedding, vector_store["embeddings"])[0]

    # Get top k indices
    top_indices = np.argsort(similarities)[::-1][:top_k]

    # Format results to match ChromaDB output structure
    results = {
        "ids": [[vector_store["ids"][i] for i in top_indices]],
        "documents": [[vector_store["documents"][i] for i in top_indices]],
        "metadatas": [[vector_store["metadatas"][i] for i in top_indices]],
        "distances": [[1 - similarities[i] for i in top_indices]]
    }

    return results


# ============================================================================
# Streamlit UI
# ============================================================================

def main():
    """Main Streamlit application."""

    # Page configuration
    st.set_page_config(
        page_title="Semantic Search: Lindsay's Substack",
        page_icon="🔍",
        layout="wide"
    )

    # Title and description
    st.title("🔍 Semantic Search over Lindsay's Substack")
    st.markdown("""
    Search across all my Substack posts using **semantic similarity**—not just keyword matching.
    Ask questions in natural language and find the most relevant passages from my writing.
    """)

    # Error handling for missing CSV
    try:
        # Load model and vector store
        model = load_model()
        vector_store = build_vector_store(model)

        # Get total number of chunks
        total_chunks = len(vector_store["ids"])
        total_docs = len(set([meta["title"] for meta in vector_store["metadatas"]]))

        st.caption(f"📚 Indexed {total_chunks} passages from {total_docs} articles")

    except FileNotFoundError as e:
        st.error(str(e))
        st.info("""
        **To use this app:**
        1. Create a file named `substack_posts.csv` in the same directory as this app
        2. Include columns: `title`, `url`, `date`, `text`
        3. Fill in your Substack articles' content
        4. Reload this page
        """)
        st.stop()
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        st.stop()

    st.markdown("---")

    # Search interface
    col1, col2 = st.columns([3, 1])

    with col1:
        query = st.text_input(
            "Enter your search query:",
            placeholder="e.g., 'How do deepfakes impact trust online?'",
            help="Ask a question or describe what you're looking for"
        )

    with col2:
        top_k = st.slider(
            "Number of results:",
            min_value=1,
            max_value=10,
            value=5,
            help="How many matching passages to show"
        )

    # Perform search when query is entered
    if query and query.strip():
        with st.spinner("🔎 Searching..."):
            results = search(query, vector_store, model, top_k)

        # Display results
        st.markdown("### Results")

        if results["ids"] and len(results["ids"][0]) > 0:
            for i in range(len(results["ids"][0])):
                metadata = results["metadatas"][0][i]
                document = results["documents"][0][i]

                # Display each result
                st.subheader(metadata["title"])
                st.caption(f"📅 {metadata['date']}")
                st.write(document)
                st.markdown(f"[📖 Read full article]({metadata['url']})")

                if i < len(results["ids"][0]) - 1:
                    st.markdown("---")
        else:
            st.warning("No results found. Try a different query.")

    # Expandable explanation
    with st.expander("ℹ️ How this works"):
        st.markdown("""
        **Semantic Search Pipeline:**

        1. **Chunking**: Each Substack article is split into smaller passages (~800 characters)
        2. **Embedding**: Passages are converted to vector representations using a SentenceTransformer model (`all-MiniLM-L6-v2`)
        3. **Vector Storage**: Embeddings are cached in memory for fast similarity search
        4. **Query**: Your search query is embedded using the same model
        5. **Matching**: The system finds the most semantically similar passages using cosine similarity

        This means you can search by **meaning** rather than exact keywords—ask questions naturally!
        """)

    # Footer
    st.markdown("---")
    st.markdown(
        '<div style="text-align: center; color: gray; font-size: 0.9em;">'
        'Built with Streamlit and Sentence Transformers'
        '</div>',
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
