import json
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from langchain_openai import ChatOpenAI  # OpenAI LLM
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import os
import logging
from datetime import datetime
import uuid
import pandas as pd
import re

# Load env
load_dotenv()
OPENAI_KEY = os.getenv('OPENAI_API_KEY')
if not OPENAI_KEY:
    raise ValueError("Set OPENAI_API_KEY in .env")

# Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
log = logging.getLogger(__name__)

# Load retriever components
model = SentenceTransformer('all-MiniLM-L6-v2')
index = faiss.read_index('faiss_index.bin')
with open('metadata.json', 'r') as f:
    metadata = json.load(f)

# Load paper metadata for titles and URLs
def load_paper_metadata():
    """Load paper metadata and create mapping from paper ID to title and URL."""
    metadata_path = os.path.join(os.path.dirname(__file__), 'papers_metadata.csv')
    paper_map = {}
    
    try:
        df = pd.read_csv(metadata_path)
        for _, row in df.iterrows():
            doi_url = str(row.get('doi_url', ''))
            title = str(row.get('title', 'Unknown Title'))
            
            # Extract arxiv ID from URL (e.g., "2111.01243" from "https://arxiv.org/abs/2111.01243")
            # Handle both 4-digit and 5-digit IDs (e.g., "2111.01243" or "2501.09136")
            arxiv_match = re.search(r'arxiv\.org/abs/(\d{4}\.\d{4,5})', doi_url)
            if arxiv_match:
                base_id = arxiv_match.group(1)
                # Map base ID (without version)
                paper_map[base_id] = {'title': title, 'url': doi_url}
                # Map with version suffixes (v1, v2, v3, v4, v5, etc.)
                for v in ['v1', 'v2', 'v3', 'v4', 'v5', 'v6', 'v7', 'v8', 'v9']:
                    paper_map[f"{base_id}{v}"] = {'title': title, 'url': doi_url}
            elif doi_url and doi_url != 'nan' and doi_url.startswith('http'):
                # Handle non-arxiv URLs (e.g., blog posts)
                # Try to extract a meaningful ID from the title or use a hash
                # For now, we'll need to match by checking if source filename matches title
                # This is a fallback - ideally we'd have a better mapping
                pass
        
        log.info(f"Loaded {len(set(m['title'] for m in paper_map.values()))} unique papers, {len(paper_map)} ID mappings")
    except Exception as e:
        log.warning(f"Could not load paper metadata: {e}. Using paper IDs only.")
    
    return paper_map

# Load paper metadata mapping
paper_metadata_map = load_paper_metadata()

def get_paper_info(paper_id):
    """Get paper title and URL from paper ID."""
    # Try exact match first (handles both "2510.25518" and "2510.25518v1")
    if paper_id in paper_metadata_map:
        return paper_metadata_map[paper_id]
    
    # Try without version suffix (e.g., "2510.25518v1" -> "2510.25518")
    base_id = re.sub(r'v\d+$', '', paper_id)
    if base_id and base_id in paper_metadata_map:
        return paper_metadata_map[base_id]
    
    # Fallback: return ID as title with arxiv URL
    arxiv_id_match = re.match(r'(\d{4}\.\d{4,5})', paper_id)
    if arxiv_id_match:
        base = arxiv_id_match.group(1)
        return {'title': paper_id, 'url': f'https://arxiv.org/abs/{base}'}
    
    return {'title': paper_id, 'url': '#'}


def retrieve_chunks(query: str, k: int = 5):
    """
    Retrieve top-k chunks.

    Returns:
        context (str): Textual context passed to the LLM.
        chunks (list[dict]): List of chunk dicts with keys:
            - source: paper id
            - chunk_id: chunk index within that paper
            - score: similarity score
            - text: chunk text
    """
    q_emb = model.encode([query])
    q_norm = q_emb / np.linalg.norm(q_emb, axis=1, keepdims=True)
    scores, indices = index.search(q_norm.astype('float32'), k)

    # Chunks are in the chunks/ directory
    chunks_base_path = os.path.join(os.path.dirname(__file__), 'chunks')

    context = ""
    chunks = []
    for score, idx in zip(scores[0], indices[0]):
        meta = metadata[idx]
        jsonl_path = os.path.join(chunks_base_path, f"{meta['source']}_chunks.jsonl")
        try:
            with open(jsonl_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                if meta['chunk_id'] < len(lines):
                    # Use full chunk text instead of truncating
                    chunk_text = json.loads(lines[meta['chunk_id']])['text']
                else:
                    chunk_text = "Chunk not found."
        except Exception as e:
            chunk_text = f"Error loading chunk: {str(e)}"

        # Get paper title and URL
        paper_info = get_paper_info(meta["source"])
        
        chunks.append(
            {
                "source": meta["source"],
                "title": paper_info['title'],
                "url": paper_info['url'],
                "chunk_id": meta["chunk_id"],
                "score": float(score),
                "text": chunk_text,
            }
        )
        context += f"Score: {score:.3f}\n{chunk_text}\nSource: {meta['source']}\n\n"

    return context, chunks

# OpenAI LLM (cheap & stable)
llm = ChatOpenAI(model="gpt-4o-mini", api_key=OPENAI_KEY, temperature=0.1)

# Agentic prompt
prompt = ChatPromptTemplate.from_template("""
You are an ethical NLP agent on agentic RAG and hallucinations.

Query: {query}

Retrieved context (use only this to avoid hallucinations):
{context}

Plan & Reason step-by-step:
1. Analyze query: Key concepts (e.g., RAG planning, faithfulness)?
2. Use context: Summarize relevant facts, cite sources inline using [Source: PAPER_ID].
3. Mitigate hallucinations: Explicitly flag any gaps or uncertainty (e.g., "Papers limited on multilingual").
4. Generate answer: Concise, grounded, ethical (fairness/bias notes).
5. At the end, add a short "Sources:" section listing the unique paper ids you used, e.g. "Sources: [Source: 2507.18910], [Source: 2508.03860v2]".

Final Answer:
""")

# Chain
chain = prompt | llm

def run_agent(query):
    corr_id = str(uuid.uuid4())
    start = datetime.now()
    log.info(f"Query: {query} | ID: {corr_id}")
    
    try:
        context, chunks = retrieve_chunks(query, k=5)
        result = chain.invoke({"query": query, "context": context})
        
        end = datetime.now()
        latency = (end - start).total_seconds() * 1000

        # Build structured reference list from retrieved chunks
        refs_by_source = {}
        for ch in chunks:
            src = ch["source"]
            score = ch["score"]
            if src not in refs_by_source or score > refs_by_source[src]["top_score"]:
                refs_by_source[src] = {
                    "source": src,
                    "title": ch.get("title", src),
                    "url": ch.get("url", f"https://arxiv.org/abs/{src}"),
                    "top_score": score,
                }

        references = list(refs_by_source.values())
        answer_text = result.content
        
        log_entry = {
            "id": corr_id,
            "query": query,
            "context_snippet": context[:200] + "...",
            "response": answer_text,
            "references": references,
            "latency_ms": latency,
            "k": 5,
            "model": "gpt-4o-mini"
        }
        with open('agent_logs.jsonl', 'a') as f:
            f.write(json.dumps(log_entry) + '\n')
        
        log.info(f"Done: {latency:.0f}ms | ID: {corr_id}")
        return {
            "answer": answer_text,
            "references": references,
            "latency_ms": latency,
        }
    except Exception as e:
        log.error(f"Error {corr_id}: {e}")
        return {
            "answer": f"Error: {e}. Retry.",
            "references": [],
            "latency_ms": None,
        }

# CLI Demo
if __name__ == "__main__":
    print("Ethical NLP Agent Demo (OpenAI + RAG). Type 'quit' to exit.")
    while True:
        q = input("\nQuery: ")
        if q.lower() == 'quit':
            break
        result = run_agent(q)
        if isinstance(result, dict):
            print("\nResponse:\n", result.get("answer", ""))
            refs = result.get("references", [])
            if refs:
                print("\nSources:")
                for r in refs:
                    title = r.get('title', r['source'])
                    url = r.get('url', '#')
                    print(f"- {title}")
                    print(f"  URL: {url} (similarity: {r['top_score']:.3f})")
        else:
            # Backwards fallback if run_agent is changed elsewhere
            print("\nResponse:\n", result)
