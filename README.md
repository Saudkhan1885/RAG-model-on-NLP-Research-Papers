# 🤖 Ethical NLP Agentic RAG System

A Retrieval-Augmented Generation (RAG) system that provides accurate, citation-grounded answers about Natural Language Processing, Agentic RAG, and ethical AI topics. The system retrieves relevant information from a curated collection of 38+ academic papers and generates responses with proper source citations.

## 🌟 Features

- **Agentic RAG Architecture**: Combines retrieval mechanisms with generative AI for accurate, grounded responses
- **Paper-Based Knowledge**: Indexed 38+ academic papers on NLP, RAG, hallucinations, and ethical AI
- **Source Citations**: Every answer includes clickable references to the original papers
- **Streamlit Web UI**: Beautiful, ChatGPT-like interface for interactive queries
- **Hallucination Mitigation**: Built-in prompts and reasoning steps to reduce AI hallucinations
- **Monitoring & Metrics**: Prometheus/Grafana integration for performance tracking

## 📋 Table of Contents

- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [UI Features](#ui-features)
- [Monitoring with Prometheus & Grafana](#monitoring-with-prometheus--grafana)
- [Architecture](#architecture)
- [Project Components](#project-components)

## 📁 Project Structure

```
NLP-Agentic-Assignment/
├── agent.py                 # Core RAG agent with retrieval and generation
├── app.py                   # Streamlit web interface
├── metrics_exporter.py      # Prometheus metrics exporter
├── prometheus.yml           # Prometheus configuration
├── papers_metadata.csv      # Paper titles, authors, URLs mapping
├── metadata.json            # Chunk metadata for FAISS index
├── faiss_index.bin          # FAISS vector index for retrieval
├── chunks/                  # Document chunks (JSONL format)
├── embeddings/              # Pre-computed embeddings
├── clean_texts/            # Processed paper texts
├── NLP-Papers/             # Original PDF papers
└── README.md               # This file
```

## 🔧 Prerequisites

- Python 3.8+
- OpenAI API key
- (Optional) Prometheus & Grafana for monitoring

## 📦 Installation

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd NLP-Agentic-Assignment
```

### 2. Create Virtual Environment

```bash
python -m venv nlp_env
source nlp_env/bin/activate  # On Windows: nlp_env\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Required packages:**
- `sentence-transformers` - For embeddings
- `faiss-cpu` or `faiss-gpu` - Vector similarity search
- `langchain-openai` - OpenAI LLM integration
- `streamlit` - Web UI
- `pandas` - Data handling
- `python-dotenv` - Environment variables
- `prometheus-client` - Metrics export (optional)

### 4. Set Up Environment Variables

Create a `.env` file in the root directory:

```bash
OPENAI_API_KEY=your_openai_api_key_here
```

**⚠️ Important**: Never commit your `.env` file to Git. It's already in `.gitignore`.

## ⚙️ Configuration

The system uses the following default settings (can be modified in `agent.py`):

- **Embedding Model**: `all-MiniLM-L6-v2` (384 dimensions)
- **LLM Model**: `gpt-4o-mini` (OpenAI)
- **Retrieval**: Top-5 chunks (k=5)
- **Temperature**: 0.1 (for consistent responses)

## 🚀 Usage

### Command Line Interface

Run the agent interactively:

```bash
python agent.py
```

Example interaction:
```
Query: How does agentic RAG mitigate hallucinations?

Response:
[AI-generated answer with citations]

Sources:
- Recent Advances in Agentic RAG Systems
  URL: https://arxiv.org/abs/2507.18910 (similarity: 0.623)
```

### Web Interface (Streamlit)

Launch the web UI:

```bash
streamlit run app.py
```

The interface will open at `http://localhost:8501`

## 🎨 UI Features

### Main Chat Interface

- **Chat History**: Persistent conversation history
- **Query Input**: Natural language questions about NLP topics
- **Answer Display**: Formatted responses with citations
- **Reasoning Steps**: Expandable section showing AI reasoning process
- **Source Links**: Clickable paper titles linking to arXiv/DOI pages
- **Similarity Scores**: Shows retrieval relevance scores

### Sidebar Features

- **Metrics Logging**: Manual rating system for:
  - **AR (Answer Relevance)**: 1-5 scale
  - **HR (Hallucination Rate)**: 0.0-1.0 scale
  - **Unique Papers**: Number of distinct sources
- **Performance Stats**: Average metrics display
- **Chat Management**: Clear conversation history

### Example Queries

- "How does agentic RAG mitigate hallucinations ethically?"
- "What are faithfulness metrics for RAG systems?"
- "Explain multi-step reasoning in agentic NLP systems"
- "What are the gaps in ethical RAG for bias detection?"

## 📊 Monitoring with Prometheus & Grafana

### Setting Up Prometheus

1. **Install Prometheus** (if not already installed):
   ```bash
   # macOS
   brew install prometheus
   
   # Linux
   wget https://github.com/prometheus/prometheus/releases/download/v2.45.0/prometheus-2.45.0.linux-amd64.tar.gz
   tar xvfz prometheus-*.tar.gz
   ```

2. **Start Metrics Exporter**:
   ```bash
   python metrics_exporter.py
   ```
   This starts an HTTP server on port 8000 exposing Prometheus metrics.

3. **Start Prometheus**:
   ```bash
   prometheus --config.file=prometheus.yml
   ```
   Prometheus will scrape metrics from `localhost:8000` every 15 seconds.

4. **Access Prometheus UI**: `http://localhost:9090`

### Setting Up Grafana

1. **Install Grafana**:
   ```bash
   # macOS
   brew install grafana
   
   # Linux
   wget https://dl.grafana.com/oss/release/grafana-10.0.0.linux-amd64.tar.gz
   tar -zxvf grafana-*.tar.gz
   ```

2. **Start Grafana**:
   ```bash
   grafana-server
   ```
   Access at `http://localhost:3000` (default login: admin/admin)

3. **Add Prometheus Data Source**:
   - Go to Configuration → Data Sources
   - Add Prometheus
   - URL: `http://localhost:9090`
   - Save & Test

4. **Create Dashboards**:
   - Import dashboard or create custom panels
   - Metrics available:
     - `avg_ar` - Average Answer Relevance
     - `avg_hr` - Average Hallucination Rate
     - `avg_cp` - Average Context Precision
     - `avg_latency_ms` - Average Response Latency

### Metrics Exported

The `metrics_exporter.py` script exports:

- **avg_ar**: Average Answer Relevance (1-5 scale)
- **avg_hr**: Average Hallucination Rate (0.0-1.0 scale)
- **avg_cp**: Average Context Precision
- **avg_latency_ms**: Average response latency in milliseconds

Metrics are read from `experiment_results.csv` and updated every 15 seconds.

## 🏗️ Architecture

### RAG Pipeline

```
User Query
    ↓
Query Embedding (SentenceTransformer)
    ↓
Vector Search (FAISS) → Top-k Chunks
    ↓
Context Assembly
    ↓
LLM Generation (OpenAI GPT-4o-mini)
    ↓
Answer + Citations
```

### Components

1. **Retriever**: FAISS-based semantic search over document chunks
2. **Embedder**: SentenceTransformer model for query/document encoding
3. **Generator**: OpenAI LLM with agentic prompting
4. **Citation System**: Maps paper IDs to titles and URLs

## 📚 Project Components

### Core Files

- **`agent.py`**: Main RAG agent implementation
  - `retrieve_chunks()`: Semantic retrieval from FAISS index
  - `run_agent()`: End-to-end query processing
  - `load_paper_metadata()`: Paper title/URL mapping

- **`app.py`**: Streamlit web interface
  - Chat interface
  - Metrics logging sidebar
  - Reference display

- **`metrics_exporter.py`**: Prometheus metrics exporter
  - Reads from `experiment_results.csv`
  - Exposes metrics on port 8000

### Data Files

- **`papers_metadata.csv`**: Paper metadata (titles, authors, URLs)
- **`metadata.json`**: Chunk-to-paper mapping
- **`faiss_index.bin`**: Pre-built vector index
- **`chunks/`**: Document chunks in JSONL format
- **`embeddings/`**: Pre-computed embeddings (optional, can regenerate)

### Notebooks (Optional)

- `extraction_cleaning.ipynb`: PDF extraction and text cleaning
- `chunking.ipynb`: Document chunking process
- `embeddings.ipynb`: Embedding generation
- `retriever_setup.ipynb`: FAISS index creation
- `experiments.ipynb`: Experimentation and evaluation

## 🔍 How It Works

1. **Query Processing**: User query is embedded using SentenceTransformer
2. **Retrieval**: FAISS searches for top-k most similar chunks
3. **Context Assembly**: Retrieved chunks are formatted with scores and sources
4. **Generation**: LLM generates answer using retrieved context
5. **Citation**: Paper IDs are mapped to titles and URLs from metadata
6. **Display**: Answer and references are shown in the UI

## 🛠️ Troubleshooting

### Common Issues

**"Error loading chunk"**
- Ensure `chunks/` directory exists with JSONL files
- Check file permissions

**"Could not load paper metadata"**
- Verify `papers_metadata.csv` exists in root directory
- Check CSV format and encoding

**FAISS index not found**
- Ensure `faiss_index.bin` exists
- Rebuild index using `retriever_setup.ipynb` if needed

**OpenAI API errors**
- Verify `.env` file has correct `OPENAI_API_KEY`
- Check API quota and billing

**Streamlit not starting**
- Ensure port 8501 is available
- Try: `streamlit run app.py --server.port 8502`

## 📝 Notes

- The system is designed for academic/research queries about NLP topics
- Responses are grounded in the provided paper corpus
- For best results, ask questions related to:
  - RAG systems
  - Hallucination mitigation
  - Ethical AI
  - NLP techniques
  - Agentic systems

## 🤝 Contributing

This is a research/educational project. Feel free to:
- Report issues
- Suggest improvements
- Add more papers to the corpus
- Enhance the UI

## 📄 License

[Add your license here]

## 🙏 Acknowledgments

- Papers from arXiv and other sources
- OpenAI for GPT models
- SentenceTransformers for embeddings
- FAISS for efficient similarity search
- Streamlit for the web framework

---

**Built with ❤️ for ethical AI research**
