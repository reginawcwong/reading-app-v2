"""Embedding generation and similarity search"""
import json
import os
from typing import List

import numpy as np
import requests
from openai import OpenAI
from supabase import Client


OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings"


def get_embedding(client: OpenAI, text: str) -> List[float]:
    """Calls the embedding model via OpenRouter's embeddings HTTP API.

    NOTE: We bypass the OpenAI Python client's embeddings helper because
    its response parser is not compatible with OpenRouter's embeddings
    responses in this environment (it was raising 'NoneType' errors).
    """

    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set; cannot generate embeddings.")

    payload = {
        "model": "openai/text-embedding-3-small",
        "input": [text.replace("\n", " ")],
    }

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        # Optional but recommended metadata
        "X-Title": "reading-app-embeddings",
    }

    response = requests.post(
        OPENROUTER_EMBEDDINGS_URL,
        headers=headers,
        json=payload,
        timeout=30,
    )
    response.raise_for_status()

    data = response.json()
    if "data" not in data or not data["data"]:
        raise RuntimeError(f"Invalid embedding response from OpenRouter: {data}")

    return data["data"][0]["embedding"]


def retrieve_semantic(supabase: Client, doc_id: int, query: str, client: OpenAI, user_id: str = None) -> str:
    """Perform semantic search on document embeddings."""
    try:
        # 1. Embed the user's query
        print(f"[Retrieval] Embedding query: {query[:100]}")
        query_vector = get_embedding(client, query)
        print(f"[Retrieval] Query vector shape: {len(query_vector)}")
        
        # 2. Query embeddings table for the document
        print(f"[Retrieval] Fetching embeddings for doc_id: {doc_id}, user_id: {user_id}")
        # Note: embeddings table doesn't have user_id column - RLS policy enforces via document ownership
        response = supabase.table("embeddings").select("*").eq("doc_id", doc_id).execute()
        
        if not response.data or len(response.data) == 0:
            print(f"[Retrieval] No embeddings found for doc_id: {doc_id}")
            return "No content found in the document."
        
        print(f"[Retrieval] Found {len(response.data)} embeddings")
        
        # 3. Calculate cosine similarity for each chunk
        scores = []
        for idx, row in enumerate(response.data):
            try:
                embedding_data = row['embedding']
                if isinstance(embedding_data, str):
                    embedding_data = json.loads(embedding_data)
                
                embedding = np.array(embedding_data, dtype=np.float32)
                query_vec = np.array(query_vector, dtype=np.float32)
                
                # Cosine similarity
                dot_product = np.dot(embedding, query_vec)
                norm_a = np.linalg.norm(embedding)
                norm_b = np.linalg.norm(query_vec)
                similarity = dot_product / (norm_a * norm_b + 1e-10)
                
                scores.append({
                    "content": row['content'], 
                    "score": float(similarity)
                })
                print(f"[Retrieval] Chunk {idx}: similarity = {similarity:.4f}")
            except Exception as e:
                print(f"[Retrieval] Error processing embedding {idx}: {e}")
                continue
        
        if not scores:
            print("[Retrieval] No valid scores calculated")
            return "Error processing document embeddings."
        
        # 4. Sort by similarity and get top 5
        scores.sort(key=lambda x: x['score'], reverse=True)
        top_chunks = scores[:5]
        
        print(f"[Retrieval] Top scores: {[s['score'] for s in top_chunks]}")
        
        if not top_chunks or top_chunks[0]['score'] < 0.1:
            print(f"[Retrieval] Low similarity scores. Top score: {top_chunks[0]['score'] if top_chunks else 'N/A'}")
            if top_chunks:
                return top_chunks[0]['content']
            return "No relevant context found in the document."
        
        chunks = [chunk['content'] for chunk in top_chunks]
        result = "\n---\n".join(chunks)
        print(f"[Retrieval] Returning {len(chunks)} chunks")
        return result
    except Exception as e:
        print(f"[Retrieval] Error: {e}")
        import traceback
        traceback.print_exc()
        return f"Error retrieving context: {str(e)}"
