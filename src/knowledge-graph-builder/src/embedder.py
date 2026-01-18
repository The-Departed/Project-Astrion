"""
Embedder Module.
Generates dense vector embeddings for knowledge graph nodes using Sentence Transformers.
"""

from typing import Dict, List, Tuple
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
import json
from tqdm import tqdm

from .config import EMBEDDING_MODEL, EMBEDDING_BATCH_SIZE, EMBEDDING_DIMENSION


class NodeEmbedder:
    """Generates embeddings for knowledge graph nodes."""
    
    def __init__(self, model_name: str = EMBEDDING_MODEL, device: str = None):
        """
        Initialize node embedder.
        
        Args:
            model_name: Name of the SentenceTransformer model
            device: Device to use ('cuda', 'cpu', or None for auto)
        """
        self.model_name = model_name
        
        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name, device=device)
        print(f"✓ Model loaded (dimension: {self.model.get_sentence_embedding_dimension()})")
        
        self.embeddings: Dict[str, np.ndarray] = {}
        self.node_order: List[str] = []
    
    def embed_nodes(self, node_texts: Dict[str, str], 
                   batch_size: int = EMBEDDING_BATCH_SIZE,
                   show_progress: bool = True) -> Dict[str, np.ndarray]:
        """
        Generate embeddings for all nodes.
        
        Args:
            node_texts: Dictionary mapping node IDs to text descriptions
            batch_size: Batch size for embedding generation
            show_progress: Whether to show progress bar
        
        Returns:
            Dictionary mapping node IDs to embedding vectors
        """
        print(f"Generating embeddings for {len(node_texts)} nodes...")
        
        # Prepare data
        node_ids = list(node_texts.keys())
        texts = [node_texts[nid] for nid in node_ids]
        
        # Generate embeddings in batches
        all_embeddings = []
        
        if show_progress:
            iterator = tqdm(range(0, len(texts), batch_size), desc="Embedding batches")
        else:
            iterator = range(0, len(texts), batch_size)
        
        for i in iterator:
            batch_texts = texts[i:i + batch_size]
            batch_embeddings = self.model.encode(
                batch_texts,
                convert_to_numpy=True,
                show_progress_bar=False
            )
            all_embeddings.append(batch_embeddings)
        
        # Concatenate all embeddings
        all_embeddings = np.vstack(all_embeddings)
        
        # Store in dictionary
        for node_id, embedding in zip(node_ids, all_embeddings):
            self.embeddings[node_id] = embedding
        
        self.node_order = node_ids
        
        print(f"✓ Generated {len(self.embeddings)} embeddings")
        print(f"  Embedding dimension: {all_embeddings.shape[1]}")
        
        return self.embeddings
    
    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        
        Args:
            text: Input text
        
        Returns:
            Embedding vector
        """
        return self.model.encode(text, convert_to_numpy=True)
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for multiple texts.
        
        Args:
            texts: List of input texts
        
        Returns:
            Array of embedding vectors
        """
        return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    
    def get_embeddings_matrix(self) -> Tuple[np.ndarray, List[str]]:
        """
        Get embeddings as a matrix with corresponding node IDs.
        
        Returns:
            Tuple of (embeddings matrix, list of node IDs)
        """
        if not self.embeddings:
            raise ValueError("No embeddings generated yet. Call embed_nodes first.")
        
        embeddings_list = [self.embeddings[nid] for nid in self.node_order]
        embeddings_matrix = np.vstack(embeddings_list)
        
        return embeddings_matrix, self.node_order
    
    def save_embeddings(self, output_path: Path, 
                       node_id_map_path: Path = None) -> None:
        """
        Save embeddings to file.
        
        Args:
            output_path: Path to save embeddings (.npy file)
            node_id_map_path: Optional path to save node ID mapping
        """
        embeddings_matrix, node_ids = self.get_embeddings_matrix()
        
        # Save embeddings
        np.save(output_path, embeddings_matrix)
        print(f"✓ Saved embeddings to {output_path}")
        print(f"  Shape: {embeddings_matrix.shape}")
        
        # Save node ID mapping if requested
        if node_id_map_path:
            node_id_map = {
                "node_ids": node_ids,
                "model": self.model_name,
                "dimension": embeddings_matrix.shape[1],
                "num_nodes": len(node_ids)
            }
            
            with open(node_id_map_path, 'w', encoding='utf-8') as f:
                json.dump(node_id_map, f, indent=2)
            
            print(f"✓ Saved node ID mapping to {node_id_map_path}")
    
    def load_embeddings(self, embeddings_path: Path,
                       node_id_map_path: Path) -> None:
        """
        Load embeddings from file.
        
        Args:
            embeddings_path: Path to embeddings file
            node_id_map_path: Path to node ID mapping file
        """
        print(f"Loading embeddings from {embeddings_path}...")
        
        # Load embeddings matrix
        embeddings_matrix = np.load(embeddings_path)
        
        # Load node ID mapping
        with open(node_id_map_path, 'r', encoding='utf-8') as f:
            node_id_map = json.load(f)
        
        node_ids = node_id_map['node_ids']
        
        # Reconstruct embeddings dictionary
        self.embeddings = {
            node_id: embeddings_matrix[i]
            for i, node_id in enumerate(node_ids)
        }
        self.node_order = node_ids
        
        print(f"✓ Loaded {len(self.embeddings)} embeddings")
        print(f"  Shape: {embeddings_matrix.shape}")
    
    def compute_similarity(self, node_id1: str, node_id2: str) -> float:
        """
        Compute cosine similarity between two node embeddings.
        
        Args:
            node_id1: First node ID
            node_id2: Second node ID
        
        Returns:
            Cosine similarity score
        """
        if node_id1 not in self.embeddings or node_id2 not in self.embeddings:
            raise ValueError("One or both node IDs not found in embeddings")
        
        emb1 = self.embeddings[node_id1]
        emb2 = self.embeddings[node_id2]
        
        # Cosine similarity
        similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        return float(similarity)
    
    def find_most_similar(self, node_id: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Find most similar nodes to a given node.
        
        Args:
            node_id: Query node ID
            top_k: Number of results to return
        
        Returns:
            List of (node_id, similarity_score) tuples
        """
        if node_id not in self.embeddings:
            raise ValueError(f"Node ID {node_id} not found in embeddings")
        
        query_emb = self.embeddings[node_id]
        
        # Compute similarities
        similarities = []
        for nid, emb in self.embeddings.items():
            if nid != node_id:
                sim = np.dot(query_emb, emb) / (np.linalg.norm(query_emb) * np.linalg.norm(emb))
                similarities.append((nid, float(sim)))
        
        # Sort and return top-k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]


if __name__ == "__main__":
    from .config import NODE_EMBEDDINGS_FILE, NODE_ID_MAP_FILE, PROCESSED_DATA_DIR
    
    # Load node texts
    node_texts_path = PROCESSED_DATA_DIR / "node_texts.json"
    
    if not node_texts_path.exists():
        print("Node texts file not found. Run enricher.py first.")
    else:
        print("Loading node texts...")
        with open(node_texts_path, 'r', encoding='utf-8') as f:
            node_texts = json.load(f)
        
        print(f"  Loaded {len(node_texts)} node texts")
        
        # Create embedder
        embedder = NodeEmbedder()
        
        # Generate embeddings
        embedder.embed_nodes(node_texts)
        
        # Save embeddings
        embedder.save_embeddings(NODE_EMBEDDINGS_FILE, NODE_ID_MAP_FILE)
        
        # Example: Find similar nodes
        if node_texts:
            sample_node = list(node_texts.keys())[0]
            print(f"\nExample: Most similar nodes to '{sample_node}':")
            similar = embedder.find_most_similar(sample_node, top_k=5)
            for nid, score in similar:
                text = node_texts.get(nid, "")[:80]
                print(f"  {nid}: {score:.3f} - {text}...")
