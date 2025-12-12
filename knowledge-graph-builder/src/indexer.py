"""
Indexer Module.
Builds FAISS index for fast similarity search over knowledge graph nodes.
"""

from typing import Dict, List, Tuple, Optional
import numpy as np
from pathlib import Path
import faiss
import json

from .embedder import NodeEmbedder


class KGIndexer:
    """Fast indexer for knowledge graph node embeddings using FAISS."""
    
    def __init__(self, dimension: int = None):
        """
        Initialize indexer.
        
        Args:
            dimension: Embedding dimension (auto-detected if not provided)
        """
        self.dimension = dimension
        self.index: Optional[faiss.Index] = None
        self.node_ids: List[str] = []
        self.embedder: Optional[NodeEmbedder] = None
    
    def build_index(self, embeddings_matrix: np.ndarray, 
                   node_ids: List[str],
                   index_type: str = "Flat") -> None:
        """
        Build FAISS index from embeddings.
        
        Args:
            embeddings_matrix: Matrix of embeddings (n_nodes x dimension)
            node_ids: List of node IDs corresponding to embeddings
            index_type: Type of FAISS index ("Flat" or "IVF")
        """
        print(f"Building FAISS index ({index_type})...")
        
        if len(embeddings_matrix) != len(node_ids):
            raise ValueError("Number of embeddings must match number of node IDs")
        
        self.dimension = embeddings_matrix.shape[1]
        self.node_ids = node_ids
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings_matrix)
        
        if index_type == "Flat":
            # Flat index - exact search
            self.index = faiss.IndexFlatIP(self.dimension)  # Inner Product for cosine
            self.index.add(embeddings_matrix)
        
        elif index_type == "IVF":
            # IVF index - approximate search
            nlist = min(100, len(embeddings_matrix) // 10)  # Number of clusters
            quantizer = faiss.IndexFlatIP(self.dimension)
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, nlist)
            
            # Train index
            print(f"  Training IVF index with {nlist} clusters...")
            self.index.train(embeddings_matrix)
            self.index.add(embeddings_matrix)
            
            # Set search parameters
            self.index.nprobe = 10  # Number of clusters to search
        
        else:
            raise ValueError(f"Unknown index type: {index_type}")
        
        print(f"✓ Built index with {self.index.ntotal} vectors")
    
    def build_from_embedder(self, embedder: NodeEmbedder, index_type: str = "Flat") -> None:
        """
        Build index directly from a NodeEmbedder.
        
        Args:
            embedder: NodeEmbedder with generated embeddings
            index_type: Type of FAISS index
        """
        self.embedder = embedder
        embeddings_matrix, node_ids = embedder.get_embeddings_matrix()
        
        # Ensure float32 for FAISS
        embeddings_matrix = embeddings_matrix.astype(np.float32)
        
        self.build_index(embeddings_matrix, node_ids, index_type)
    
    def search(self, query_embedding: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Search for nearest neighbors using query embedding.
        
        Args:
            query_embedding: Query vector
            top_k: Number of results to return
        
        Returns:
            List of (node_id, similarity_score) tuples
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index first.")
        
        # Ensure correct shape and type
        query_embedding = query_embedding.astype(np.float32).reshape(1, -1)
        
        # Normalize for cosine similarity
        faiss.normalize_L2(query_embedding)
        
        # Search
        similarities, indices = self.index.search(query_embedding, top_k)
        
        # Convert to list of tuples
        results = []
        for idx, sim in zip(indices[0], similarities[0]):
            if idx != -1 and idx < len(self.node_ids):  # Valid result
                results.append((self.node_ids[idx], float(sim)))
        
        return results
    
    def search_by_text(self, query_text: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Search using a text query.
        
        Args:
            query_text: Query text
            top_k: Number of results to return
        
        Returns:
            List of (node_id, similarity_score) tuples
        """
        if self.embedder is None:
            raise ValueError("No embedder available. Use search() with embeddings instead.")
        
        # Generate query embedding
        query_embedding = self.embedder.embed_text(query_text)
        
        return self.search(query_embedding, top_k)
    
    def search_by_node_id(self, node_id: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Search for nodes similar to a given node.
        
        Args:
            node_id: Query node ID
            top_k: Number of results to return
        
        Returns:
            List of (node_id, similarity_score) tuples
        """
        if self.embedder is None:
            raise ValueError("No embedder available.")
        
        if node_id not in self.embedder.embeddings:
            raise ValueError(f"Node ID {node_id} not found")
        
        query_embedding = self.embedder.embeddings[node_id]
        
        # Search and filter out the query node itself
        results = self.search(query_embedding, top_k + 1)
        return [(nid, score) for nid, score in results if nid != node_id][:top_k]
    
    def save_index(self, output_path: Path, metadata_path: Path = None) -> None:
        """
        Save FAISS index to file.
        
        Args:
            output_path: Path to save index
            metadata_path: Optional path to save metadata
        """
        if self.index is None:
            raise ValueError("No index to save")
        
        faiss.write_index(self.index, str(output_path))
        print(f"✓ Saved FAISS index to {output_path}")
        
        if metadata_path:
            metadata = {
                "dimension": self.dimension,
                "num_vectors": self.index.ntotal,
                "node_ids": self.node_ids,
                "index_type": self.index.__class__.__name__
            }
            
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2)
            
            print(f"✓ Saved index metadata to {metadata_path}")
    
    def load_index(self, index_path: Path, metadata_path: Path = None) -> None:
        """
        Load FAISS index from file.
        
        Args:
            index_path: Path to index file
            metadata_path: Optional path to metadata file
        """
        print(f"Loading FAISS index from {index_path}...")
        
        self.index = faiss.read_index(str(index_path))
        
        if metadata_path and metadata_path.exists():
            with open(metadata_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
            
            self.dimension = metadata['dimension']
            self.node_ids = metadata['node_ids']
            
            print(f"✓ Loaded index with {self.index.ntotal} vectors")
        else:
            print(f"✓ Loaded index (metadata not available)")
    
    def get_statistics(self) -> Dict:
        """
        Get statistics about the index.
        
        Returns:
            Dictionary with index statistics
        """
        if self.index is None:
            return {"status": "not_built"}
        
        return {
            "status": "built",
            "dimension": self.dimension,
            "num_vectors": self.index.ntotal,
            "index_type": self.index.__class__.__name__,
            "is_trained": getattr(self.index, 'is_trained', True)
        }


if __name__ == "__main__":
    from .config import (
        NODE_EMBEDDINGS_FILE,
        NODE_ID_MAP_FILE,
        FAISS_INDEX_FILE,
        PROCESSED_DATA_DIR
    )
    
    # Load embeddings
    print("Loading embeddings...")
    embeddings_matrix = np.load(NODE_EMBEDDINGS_FILE)
    
    with open(NODE_ID_MAP_FILE, 'r', encoding='utf-8') as f:
        node_id_map = json.load(f)
    
    node_ids = node_id_map['node_ids']
    
    print(f"  Loaded {len(embeddings_matrix)} embeddings")
    
    # Build index
    indexer = KGIndexer()
    indexer.build_index(embeddings_matrix, node_ids, index_type="Flat")
    
    # Save index
    indexer.save_index(
        FAISS_INDEX_FILE,
        PROCESSED_DATA_DIR / "faiss_index_metadata.json"
    )
    
    # Test search with embedder
    print("\nTesting search with embedder...")
    from .embedder import NodeEmbedder
    
    embedder = NodeEmbedder()
    embedder.load_embeddings(NODE_EMBEDDINGS_FILE, NODE_ID_MAP_FILE)
    
    indexer.embedder = embedder
    
    # Example text search
    results = indexer.search_by_text("furniture for sitting", top_k=5)
    print("\nSearch results for 'furniture for sitting':")
    for node_id, score in results:
        print(f"  {node_id}: {score:.3f}")
    
    # Print statistics
    stats = indexer.get_statistics()
    print("\nIndex Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
