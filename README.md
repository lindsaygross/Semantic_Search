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

## Deploying to Hugging Face Spaces

Hugging Face Spaces provides free hosting for Streamlit apps.

### Steps:

1. **Create a Hugging Face account** at https://huggingface.co (if you don't have one)

2. **Create a new Space:**
   - Go to https://huggingface.co/spaces
   - Click "Create new Space"
   - Choose **Streamlit** as the SDK
   - Choose a name (e.g., `substack-semantic-search`)
   - Select "Public" or "Private" visibility
   - Click "Create Space"

3. **Add your files to the Space:**

   You can either upload via the web interface or use Git:

   **Option A: Web Upload**
   - Click "Files" tab in your Space
   - Upload `app.py`, `requirements.txt`, and `substack_posts.csv`

   **Option B: Git**
   ```bash
   git clone https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME
   cd YOUR_SPACE_NAME

   # Copy your files
   cp /path/to/app.py .
   cp /path/to/requirements.txt .
   cp /path/to/substack_posts.csv .

   # Commit and push
   git add .
   git commit -m "Initial commit: Semantic search app"
   git push
   ```

4. **Wait for build:**
   - Hugging Face will automatically install dependencies from `requirements.txt`
   - The build process takes 2-5 minutes
   - Once complete, your app will be live!

5. **Access your app:**
   - URL: `https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME`

### Important Notes for Hugging Face Spaces:

- **CPU-only**: The requirements.txt uses CPU-compatible versions of PyTorch
- **Ephemeral storage**: The vector database is rebuilt each time the app restarts (which is fine for this use case)
- **Cold starts**: First load may take 10-20 seconds as embeddings are generated
- **Free tier limits**: Sufficient for personal use; upgrade if you need more resources

## Tech Stack

- **Streamlit**: Web UI framework
- **Sentence Transformers**: Embedding model (`all-MiniLM-L6-v2`)
- **scikit-learn**: Cosine similarity computation
- **Pandas**: CSV data loading

## Customization

### Change the embedding model:
Edit `app.py` and modify the model name in `load_model()`:
```python
return SentenceTransformer("your-preferred-model")
```

### Adjust chunk size:
Modify the `max_chars` parameter in the `chunk_text()` function (default: 800)

### Change number of results:
Adjust the slider range in `main()` or change the default value

## Troubleshooting

**"CSV file not found" error:**
- Ensure `substack_posts.csv` is in the same directory as `app.py`
- Check that the filename is exactly `substack_posts.csv` (case-sensitive)

**"Missing required column" error:**
- Verify your CSV has columns: `title`, `url`, `date`, `text`

**Slow performance:**
- First load generates embeddings (one-time cost)
- Subsequent searches are fast due to caching

**Out of memory on Hugging Face:**
- Reduce the number of articles
- Use a smaller embedding model
- Increase chunk size to reduce total chunks

## License

This project is open source and available for personal or educational use.

## Questions or Issues?

Feel free to open an issue or reach out if you encounter any problems!
