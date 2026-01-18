"""
Visualizer Module.
Creates interactive visualizations of the knowledge graph using PyVis and NetworkX.
"""

from typing import List, Set, Optional, Dict
import pandas as pd
from pathlib import Path
import networkx as nx
try:
    from pyvis.network import Network
    PYVIS_AVAILABLE = True
except ImportError:
    PYVIS_AVAILABLE = False
    print("Warning: pyvis not available. Interactive visualizations disabled.")

import matplotlib.pyplot as plt


class GraphVisualizer:
    """Visualizes knowledge graph structure."""
    
    def __init__(self, triples_df: pd.DataFrame = None, nodes_df: pd.DataFrame = None):
        """
        Initialize visualizer.
        
        Args:
            triples_df: DataFrame with triples
            nodes_df: DataFrame with nodes (for labels and descriptions)
        """
        self.triples_df = triples_df
        self.nodes_df = nodes_df
        self.node_info = {}
        
        if nodes_df is not None:
            self._build_node_info()
    
    def _build_node_info(self) -> None:
        """Build node information lookup from nodes DataFrame."""
        for _, node in self.nodes_df.iterrows():
            # CAST TO STRING TO PREVENT NUMPY INT ISSUES
            node_id = str(node['canonical_id'])
            self.node_info[node_id] = {
                'label': node.get('aliases', node_id),
                'definition': node.get('definition', ''),
                'pos': node.get('pos_tag', '')
            }
    
    def create_networkx_graph(self, 
                             subject_filter: Optional[Set[str]] = None,
                             predicate_filter: Optional[Set[str]] = None) -> nx.DiGraph:
        """
        Create NetworkX graph from triples.
        
        Args:
            subject_filter: Optional set of subject IDs to include
            predicate_filter: Optional set of predicates to include
        
        Returns:
            NetworkX DiGraph
        """
        G = nx.DiGraph()
        
        for _, triple in self.triples_df.iterrows():
            subj = triple['subject']
            pred = triple['predicate']
            obj = triple['object']
            
            # Apply filters
            if subject_filter and subj not in subject_filter and obj not in subject_filter:
                continue
            
            if predicate_filter and pred not in predicate_filter:
                continue
            
            # Add edge
            G.add_edge(subj, obj, relation=pred, 
                      confidence=triple.get('confidence', 1.0))
        
        return G
    
    def show_subgraph(self,
                     root_node: str,
                     depth: int = 2,
                     output_path: str = "graph.html",
                     max_nodes: int = 100) -> None:
        """
        Create interactive visualization of subgraph around a root node.
        
        Args:
            root_node: Root node ID
            depth: Maximum distance from root
            output_path: Output HTML file path
            max_nodes: Maximum number of nodes to display
        """
        if not PYVIS_AVAILABLE:
            print("PyVis not available. Install with: pip install pyvis")
            return
        
        print(f"Creating subgraph visualization for '{root_node}'...")
        
        # Find all nodes within depth
        nodes_to_include = self._get_neighborhood(root_node, depth, max_nodes)
        
        if not nodes_to_include:
            print(f"No nodes found for '{root_node}'")
            return
        
        # Create PyVis network
        net = Network(height="750px", width="100%", directed=True,
                     notebook=False, bgcolor="#ffffff", font_color="black")
        
        # Configure physics
        net.set_options("""
        {
          "physics": {
            "enabled": true,
            "barnesHut": {
              "gravitationalConstant": -8000,
              "springLength": 150,
              "springConstant": 0.04
            }
          },
          "nodes": {
            "font": {"size": 12}
          },
          "edges": {
            "arrows": {"to": {"enabled": true}},
            "font": {"size": 10, "align": "middle"}
          }
        }
        """)
        
        # Add nodes
        for node_id in nodes_to_include:
            # CAST TO STRING
            node_id_str = str(node_id)
            label = self._get_node_label(node_id)
            definition = self._get_node_definition(node_id)
            
            # Color by distance from root
            color = "#FF6B6B" if node_id == root_node else "#4ECDC4"
            
            net.add_node(node_id_str, label=label, title=definition, color=color)
        
        # Add edges
        # Add edges
        # Optimization: Filter dataframe first instead of iterating all rows
        mask = (self.triples_df['subject'].isin(nodes_to_include) & 
                self.triples_df['object'].isin(nodes_to_include))
        relevant_triples = self.triples_df[mask]
        
        edge_count = 0
        for _, triple in relevant_triples.iterrows():
            subj = triple['subject']
            obj = triple['object']
            pred = triple['predicate']
            
            # CAST TO STRING
            net.add_edge(str(subj), str(obj), label=pred, title=pred)
            edge_count += 1
        
        # Save
        net.save_graph(output_path)
        print(f"✓ Saved interactive graph with {len(nodes_to_include)} nodes and {edge_count} edges to {output_path}")
    
    def _get_neighborhood(self, root_node: str, depth: int, max_nodes: int) -> Set[str]:
        """
        Get all nodes within depth distance from root.
        
        Args:
            root_node: Starting node
            depth: Maximum depth
            max_nodes: Maximum nodes to return
        
        Returns:
            Set of node IDs
        """
        # Find all connected nodes using BFS
        visited = {root_node}
        current_level = {root_node}
        
        for _ in range(depth):
            next_level = set()
            
            for node in current_level:
                # Find neighbors
                neighbors = self._get_neighbors(node)
                next_level.update(neighbors - visited)
            
            visited.update(next_level)
            current_level = next_level
            
            if len(visited) >= max_nodes:
                break
            
            if not current_level:
                break
        
        # Limit to max_nodes
        if len(visited) > max_nodes:
            # Keep root and closest nodes
            visited = set(list(visited)[:max_nodes])
        
        return visited
    
    def _get_neighbors(self, node_id: str) -> Set[str]:
        """Get all neighboring nodes."""
        neighbors = set()
        
        # Outgoing edges
        outgoing = self.triples_df[self.triples_df['subject'] == node_id]
        neighbors.update(outgoing['object'].values)
        
        # Incoming edges
        incoming = self.triples_df[self.triples_df['object'] == node_id]
        neighbors.update(incoming['subject'].values)
        
        return neighbors
    
    def _get_node_label(self, node_id: str) -> str:
        """Get display label for node."""
        node_id_str = str(node_id)
        if node_id_str in self.node_info:
            label = self.node_info[node_id_str]['label']
            if isinstance(label, str):
                try:
                    import json
                    aliases = json.loads(label)
                    return aliases[0] if aliases else node_id_str
                except:
                    return label
            return str(label)
        
        # Default: use node ID
        return node_id_str.split(':')[-1]
    
    def _get_node_definition(self, node_id: str) -> str:
        """Get definition for node."""
        node_id_str = str(node_id)
        if node_id_str in self.node_info:
            val = self.node_info[node_id_str].get('definition', node_id_str)
            return str(val)
        return node_id_str
    
    def plot_predicate_distribution(self, output_path: str = "predicate_dist.png") -> None:
        """
        Plot distribution of predicates in the graph.
        
        Args:
            output_path: Output image path
        """
        print("Plotting predicate distribution...")
        
        predicate_counts = self.triples_df['predicate'].value_counts()
        
        plt.figure(figsize=(12, 6))
        predicate_counts.head(15).plot(kind='barh')
        plt.xlabel('Count')
        plt.ylabel('Predicate')
        plt.title('Top 15 Predicates in Knowledge Graph')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        
        print(f"✓ Saved predicate distribution plot to {output_path}")
    
    def plot_degree_distribution(self, output_path: str = "degree_dist.png") -> None:
        """
        Plot node degree distribution.
        
        Args:
            output_path: Output image path
        """
        print("Plotting degree distribution...")
        
        G = self.create_networkx_graph()
        degrees = [G.degree(node) for node in G.nodes()]
        
        plt.figure(figsize=(10, 6))
        plt.hist(degrees, bins=50, edgecolor='black', alpha=0.7)
        plt.xlabel('Node Degree')
        plt.ylabel('Frequency')
        plt.title('Node Degree Distribution')
        plt.yscale('log')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        
        print(f"✓ Saved degree distribution plot to {output_path}")
    
    def get_graph_statistics(self) -> Dict:
        """
        Get statistics about the graph.
        
        Returns:
            Dictionary with graph statistics
        """
        G = self.create_networkx_graph()
        
        stats = {
            "num_nodes": G.number_of_nodes(),
            "num_edges": G.number_of_edges(),
            "density": nx.density(G),
            "num_connected_components": nx.number_weakly_connected_components(G),
        }
        
        if G.number_of_nodes() > 0:
            degrees = [G.degree(node) for node in G.nodes()]
            stats["avg_degree"] = sum(degrees) / len(degrees)
            stats["max_degree"] = max(degrees)
        
        return stats


if __name__ == "__main__":
    from .config import TRIPLES_ENRICHED_FILE, NODES_CANONICALIZED_FILE, PROCESSED_DATA_DIR
    
    # Load data
    if not TRIPLES_ENRICHED_FILE.exists():
        print("Enriched triples file not found. Run the pipeline first.")
    else:
        print("Loading knowledge graph data...")
        triples_df = pd.read_csv(TRIPLES_ENRICHED_FILE, sep='\t')
        nodes_df = pd.read_csv(NODES_CANONICALIZED_FILE, sep='\t')
        
        print(f"  Loaded {len(triples_df)} triples and {len(nodes_df)} nodes")
        
        # Create visualizer
        viz = GraphVisualizer(triples_df, nodes_df)
        
        # Get statistics
        print("\nGraph Statistics:")
        stats = viz.get_graph_statistics()
        for key, value in stats.items():
            print(f"  {key}: {value}")
        
        # Create visualizations
        viz_dir = PROCESSED_DATA_DIR / "visualizations"
        viz_dir.mkdir(exist_ok=True)
        
        # Plot distributions
        viz.plot_predicate_distribution(str(viz_dir / "predicate_distribution.png"))
        viz.plot_degree_distribution(str(viz_dir / "degree_distribution.png"))
        
        # Create sample subgraph (find a well-connected node)
        sample_node = triples_df['subject'].value_counts().index[0]
        viz.show_subgraph(sample_node, depth=2, 
                         output_path=str(viz_dir / "sample_subgraph.html"),
                         max_nodes=50)
        
        print(f"\n✓ All visualizations saved to {viz_dir}")
