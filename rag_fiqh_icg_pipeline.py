"""
RAG Pipeline for Islamic/Fiqh Conversational Agent
Updated: Improved indexing + retrieval robustness (encoding, normalization, chunk logging)
Uses OpenAI for generation (set your API key separately)
"""

import os
import json
import glob
import re
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

# Embeddings
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

# LLM Client (OpenAI)
from openai import OpenAI

# -------------------------------------------------------------
# Configuration
# -------------------------------------------------------------
@dataclass
class Config:
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    use_faiss_index_path: str = "faiss_index.bin"
    vector_dim: int = 384
    chunk_size: int = 800
    chunk_overlap: int = 128
    retriever_k: int = 10   # increased so we don't miss relevant books
    openai_model: str = "gpt-4o-mini"  # Change if needed

config = Config()

client = OpenAI(api_key="")

# -------------------------------------------------------------
# Text normalization & helpers
# -------------------------------------------------------------
def normalize_arabic(text: str) -> str:
    text = re.sub(r'[\u0610-\u061A\u064B-\u065F\u06D6-\u06ED]', '', text)  # remove diacritics
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ئ", "ي").replace("ؤ", "و")
    text = text.replace("ة", "ه")
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def clean_text(text: str) -> str:
    text = text.replace('\r', ' ')
    text = re.sub(r"\u00A0", " ", text)
    text = re.sub(r"\s+", ' ', text)
    return text.strip()

def prepare_text_for_index(text: str) -> str:
    text = clean_text(text)
    if re.search(r'[\u0600-\u06FF]', text):
        text = normalize_arabic(text)
    return text

def chunk_text(text: str, chunk_size: int = None, overlap: int = None) -> List[str]:
    chunk_size = chunk_size or config.chunk_size
    overlap = overlap or config.chunk_overlap
    text = prepare_text_for_index(text)
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap
    return chunks

def extract_possible_citations(text: str) -> List[str]:
    patterns = [r"\(([^)]{1,80})\)", r"\[([^]]{1,80})\]"]
    citations = []
    for p in patterns:
        citations += re.findall(p, text)[:5]
    return list(dict.fromkeys([c.strip() for c in citations if c.strip()]))

# -------------------------------------------------------------
# Load documents
# -------------------------------------------------------------
def load_text_files_from_folder(folder_path: str) -> Dict[str, str]:
    docs = {}
    for path in glob.glob(os.path.join(folder_path, "**/*"), recursive=True):
        if path.lower().endswith(('.txt', '.md')):
            try:
                with open(path, 'r', encoding='utf-8', errors='strict') as f:
                    raw = f.read()
            except Exception:
                with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                    raw = f.read()
            docs[path] = raw
    return docs

# -------------------------------------------------------------
# Vector Index
# -------------------------------------------------------------
class VectorIndex:
    def __init__(self, config: Config):
        self.config = config
        self.model = SentenceTransformer(config.embedding_model_name)
        self.index = None
        self.metadatas: List[Dict] = []

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        embeddings = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        return embeddings.astype('float32')

    def build_faiss(self, embeddings: np.ndarray, metadatas: List[Dict]):
        d = embeddings.shape[1]
        self.config.vector_dim = d
        self.index = faiss.IndexFlatIP(d)
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        self.metadatas = metadatas

    def save(self, path: str):
        if self.index is None:
            raise RuntimeError("Index not built")
        faiss.write_index(self.index, path)
        with open(path + '.meta.json', 'w', encoding='utf-8') as f:
            json.dump(self.metadatas, f, ensure_ascii=False, indent=2)

    def load(self, path: str):
        self.index = faiss.read_index(path)
        with open(path + '.meta.json', 'r', encoding='utf-8') as f:
            self.metadatas = json.load(f)

    def search(self, query: str, k: int = 5, keyword_boost: float = 0.15) -> List[Tuple[float, Dict, str]]:
        """Hybrid search: semantic similarity + keyword boost if query terms found in chunk text."""
        processed_query = prepare_text_for_index(query)
        q_emb = self.model.encode([processed_query], convert_to_numpy=True).astype('float32')
        faiss.normalize_L2(q_emb)

        D, I = self.index.search(q_emb, len(self.metadatas))  # search over all, boost manually
        results = []

        # Tokenize query for keyword match
        query_terms = set(processed_query.lower().split())

        for score, idx in zip(D[0], I[0]):
            if idx < 0:
                continue
            meta = self.metadatas[idx]
            chunk_text_lower = meta.get('text', '').lower()

            # Check for keyword presence
            keyword_match = any(term in chunk_text_lower for term in query_terms if len(term) > 3)
            boosted_score = score
            if keyword_match:
                boosted_score += keyword_boost  # boost score
                meta['boosted'] = True
            else:
                meta['boosted'] = False

            results.append((float(boosted_score), meta, meta.get('text', '')))

        # Sort by boosted score
        results.sort(key=lambda x: x[0], reverse=True)

        # Return only top k
        return results[:k]

# -------------------------------------------------------------
# Prompt Template
# -------------------------------------------------------------
PROMPT_TEMPLATE = '''You are an Islamic knowledge assistant. Use ONLY the information in the provided CONTEXT.
If the answer is not in the context, say you don't know.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:
'''

def build_context_snippet(results: List[Tuple[float, Dict, str]], max_chars: int = 12000) -> str:
    snippets = []
    total_len = 0
    for score, meta, text in results:
        excerpt = (text[:1200] + '...') if len(text) > 1200 else text
        snippet = f"[source: {meta.get('source','unknown')} | school: {meta.get('school','N/A')} | score: {score:.4f}]\n{excerpt}"
        snippets.append(snippet)
        total_len += len(snippet)
        if total_len > max_chars:
            break
    return "\n\n---\n\n".join(snippets)

# -------------------------------------------------------------
# Generator
# -------------------------------------------------------------
def generate_with_openai(question: str, context: str, cfg: Config) -> str:
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    response = client.chat.completions.create(
        model=cfg.openai_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=800
    )
    return response.choices[0].message.content.strip()

# -------------------------------------------------------------
# RAG Agent
# -------------------------------------------------------------
class RAGAgent:
    def __init__(self, index: VectorIndex, cfg: Config, generator: str = 'openai'):
        self.index = index
        self.cfg = cfg
        self.generator = generator

    def ask(self, question: str, k: int = None) -> Dict:
        k = k or self.cfg.retriever_k
        results = self.index.search(question, k=k)

        if not results:
            return {'answer': "I don't know based on the provided sources.", 'sources': [], 'confident': False}

        print("\n🔍 Retrieved results:")
        for score, meta, _ in results:
            boost_flag = " (BOOSTED)" if meta.get('boosted') else ""
            print(f"  - {meta.get('source','?')} | score={score:.4f}{boost_flag}")

        context = build_context_snippet(results)
        confidence = results[0][0] >= 0.05

        if self.generator == 'openai':
            answer = generate_with_openai(question, context, self.cfg)
        else:
            raise ValueError("Unsupported generator: choose 'openai'")

        return {
            'answer': answer,
            'sources': [r[1].get('source') for r in results],
            'confident': confidence,
            'top_score': results[0][0]
        }

# -------------------------------------------------------------
# Build index from folder
# -------------------------------------------------------------
def create_index_from_folder(folder: str, index_save_path: Optional[str] = None) -> VectorIndex:
    if index_save_path and os.path.exists(index_save_path) and os.path.exists(index_save_path + ".meta.json"):
        print(f"Loading existing FAISS index from {index_save_path}...")
        v = VectorIndex(config)
        v.load(index_save_path)
        return v

    raw_docs = load_text_files_from_folder(folder)
    entries_texts = []
    metadatas = []
    file_chunk_counts = {}

    for path, text in raw_docs.items():
        prepared = prepare_text_for_index(text)
        chunks = chunk_text(prepared, chunk_size=config.chunk_size, overlap=config.chunk_overlap)
        file_chunk_counts[path] = len(chunks)

        school = None
        lower = os.path.basename(path).lower()
        if 'hanafi' in lower:
            school = 'Hanafi'
        elif 'shafi' in lower:
            school = "Shafi'i"
        elif 'maliki' in lower:
            school = 'Maliki'
        elif 'hanbali' in lower:
            school = 'Hanbali'

        for i, chunk in enumerate(chunks):
            entries_texts.append(chunk)
            meta = {
                'source': os.path.basename(path),
                'doc_id': path,
                'chunk_id': f"{os.path.basename(path)}_chunk_{i}",
                'school': school or 'N/A',
                'text': chunk,
                'citations': extract_possible_citations(chunk)
            }
            metadatas.append(meta)

    print("\nIndexing summary:")
    for p, c in file_chunk_counts.items():
        print(f"  - {os.path.basename(p)} : {c} chunks")

    v = VectorIndex(config)
    if len(entries_texts) == 0:
        raise RuntimeError("No text chunks found to index.")
    embeddings = v.embed_texts(entries_texts)
    v.build_faiss(embeddings, metadatas)
    if index_save_path:
        v.save(index_save_path)
        print(f"Saved index to {index_save_path} (+ .meta.json)")

    return v
