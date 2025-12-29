import pandas as pd
from src.visualizer import GraphVisualizer
from src.config import TRIPLES_ENRICHED_FILE, NODES_CANONICALIZED_FILE, PROCESSED_DATA_DIR

# Load data
print("Loading data...")
triples_df = pd.read_csv(TRIPLES_ENRICHED_FILE, sep='\t')
nodes_df = pd.read_csv(NODES_CANONICALIZED_FILE, sep='\t')
print(f"Loaded {len(triples_df)} triples and {len(nodes_df)} nodes.")

viz = GraphVisualizer(triples_df, nodes_df)

# Output directory
output_dir = PROCESSED_DATA_DIR / "visualizations"
output_dir.mkdir(parents=True, exist_ok=True)
output_file = output_dir / "education_graph.html"

# Generate interactive graph for a node's neighborhood
# Using a ConceptNet node as example
node_id = "cn:education_n"
print(f"Generating graph for {node_id}...")
viz.show_subgraph(node_id, depth=2, output_path=str(output_file), max_nodes=100)
print(f"Done. Check {output_file}")