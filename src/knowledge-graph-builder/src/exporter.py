"""
Exporter Module.
Exports knowledge graph data in multiple formats (TSV, JSON-LD, Parquet).
"""

from typing import Dict, List
import pandas as pd
from pathlib import Path
import json


class KGExporter:
    """Exports knowledge graph in various formats."""
    
    def __init__(self):
        """Initialize exporter."""
        self.context = {
            "@context": {
                "@vocab": "http://schema.org/",
                "kg": "http://kg.example.org/",
                "wn": "http://wordnet-rdf.princeton.edu/",
                "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
                "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
                "skos": "http://www.w3.org/2004/02/skos/core#"
            }
        }
    
    def export_triples_tsv(self, 
                          triples_df: pd.DataFrame,
                          output_path: Path) -> None:
        """
        Export triples to TSV format.
        
        Args:
            triples_df: DataFrame with triples
            output_path: Output file path
        """
        triples_df.to_csv(output_path, sep='\t', index=False, encoding='utf-8')
        print(f"✓ Exported {len(triples_df)} triples to TSV: {output_path}")
    
    def export_nodes_tsv(self,
                        nodes_df: pd.DataFrame,
                        output_path: Path) -> None:
        """
        Export nodes to TSV format.
        
        Args:
            nodes_df: DataFrame with nodes
            output_path: Output file path
        """
        nodes_df.to_csv(output_path, sep='\t', index=False, encoding='utf-8')
        print(f"✓ Exported {len(nodes_df)} nodes to TSV: {output_path}")
    
    def export_jsonld(self,
                     triples_df: pd.DataFrame,
                     nodes_df: pd.DataFrame,
                     output_path: Path) -> None:
        """
        Export knowledge graph to JSON-LD format.
        
        Args:
            triples_df: DataFrame with triples
            nodes_df: DataFrame with nodes
            output_path: Output file path
        """
        print("Exporting to JSON-LD format...")
        
        # Create graph structure
        graph = []
        
        # Add nodes
        print("  Converting nodes...")
        for _, node in nodes_df.iterrows():
            try:
                aliases = json.loads(node['aliases']) if isinstance(node['aliases'], str) else node['aliases']
            except:
                aliases = []
            
            node_obj = {
                "@id": node['canonical_id'],
                "@type": "skos:Concept",
                "skos:prefLabel": aliases[0] if aliases else node['canonical_id'],
                "skos:altLabel": aliases[1:] if len(aliases) > 1 else [],
                "skos:definition": node.get('definition', ''),
                "kg:posTag": node.get('pos_tag', '')
            }
            
            graph.append(node_obj)
        
        # Add relationships as properties
        print("  Converting triples...")
        relationships = {}
        for _, triple in triples_df.iterrows():
            subject = triple['subject']
            predicate = triple['predicate']
            obj = triple['object']
            
            if subject not in relationships:
                relationships[subject] = {}
            
            if predicate not in relationships[subject]:
                relationships[subject][predicate] = []
            
            relationships[subject][predicate].append({
                "@id": obj
            })
        
        # Merge relationships into nodes
        for node_obj in graph:
            node_id = node_obj['@id']
            if node_id in relationships:
                for pred, objects in relationships[node_id].items():
                    node_obj[f"kg:{pred}"] = objects
        
        # Create final JSON-LD document
        jsonld_doc = {
            **self.context,
            "@graph": graph
        }
        
        # Save to file
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(jsonld_doc, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Exported knowledge graph to JSON-LD: {output_path}")
    
    def export_parquet(self,
                      triples_df: pd.DataFrame,
                      output_path: Path) -> None:
        """
        Export triples to Parquet format for efficient storage.
        
        Args:
            triples_df: DataFrame with triples
            output_path: Output file path
        """
        triples_df.to_parquet(output_path, index=False, engine='pyarrow')
        print(f"✓ Exported {len(triples_df)} triples to Parquet: {output_path}")
    
    def export_nodes_parquet(self,
                            nodes_df: pd.DataFrame,
                            output_path: Path) -> None:
        """
        Export nodes to Parquet format.
        
        Args:
            nodes_df: DataFrame with nodes
            output_path: Output file path
        """
        nodes_df.to_parquet(output_path, index=False, engine='pyarrow')
        print(f"✓ Exported {len(nodes_df)} nodes to Parquet: {output_path}")
    
    def export_simple_json(self,
                          triples_df: pd.DataFrame,
                          output_path: Path) -> None:
        """
        Export triples to simple JSON format.
        
        Args:
            triples_df: DataFrame with triples
            output_path: Output file path
        """
        triples_list = []
        
        for _, row in triples_df.iterrows():
            triple = {
                "subject": row['subject'],
                "predicate": row['predicate'],
                "object": row['object'],
                "source": row.get('source', ''),
                "confidence": float(row.get('confidence', 1.0))
            }
            
            # Parse metadata if present
            if 'metadata_json' in row:
                try:
                    triple['metadata'] = json.loads(row['metadata_json'])
                except:
                    pass
            
            triples_list.append(triple)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(triples_list, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Exported {len(triples_list)} triples to JSON: {output_path}")
    
    def export_all_formats(self,
                          triples_df: pd.DataFrame,
                          nodes_df: pd.DataFrame,
                          output_dir: Path) -> None:
        """
        Export knowledge graph in all supported formats.
        
        Args:
            triples_df: DataFrame with triples
            nodes_df: DataFrame with nodes
            output_dir: Output directory
        """
        print("Exporting knowledge graph in all formats...")
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # TSV exports
        self.export_triples_tsv(triples_df, output_dir / "triples.tsv")
        self.export_nodes_tsv(nodes_df, output_dir / "nodes.tsv")
        
        # Parquet exports
        self.export_parquet(triples_df, output_dir / "triples.parquet")
        self.export_nodes_parquet(nodes_df, output_dir / "nodes.parquet")
        
        # JSON exports
        self.export_simple_json(triples_df, output_dir / "triples.json")
        
        # JSON-LD export
        self.export_jsonld(triples_df, nodes_df, output_dir / "knowledge_graph.jsonld")
        
        print(f"\n✓ All exports completed in: {output_dir}")


class KGLoader:
    """Loads knowledge graph from various formats."""
    
    @staticmethod
    def load_triples_tsv(file_path: Path) -> pd.DataFrame:
        """Load triples from TSV file."""
        df = pd.read_csv(file_path, sep='\t', encoding='utf-8')
        print(f"✓ Loaded {len(df)} triples from {file_path}")
        return df
    
    @staticmethod
    def load_nodes_tsv(file_path: Path) -> pd.DataFrame:
        """Load nodes from TSV file."""
        df = pd.read_csv(file_path, sep='\t', encoding='utf-8')
        print(f"✓ Loaded {len(df)} nodes from {file_path}")
        return df
    
    @staticmethod
    def load_parquet(file_path: Path) -> pd.DataFrame:
        """Load data from Parquet file."""
        df = pd.read_parquet(file_path, engine='pyarrow')
        print(f"✓ Loaded {len(df)} records from {file_path}")
        return df
    
    @staticmethod
    def load_json(file_path: Path) -> List[Dict]:
        """Load triples from JSON file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"✓ Loaded {len(data)} records from {file_path}")
        return data


if __name__ == "__main__":
    from .config import (
        TRIPLES_ENRICHED_FILE,
        NODES_CANONICALIZED_FILE,
        PROCESSED_DATA_DIR
    )
    
    # Check if files exist
    if not TRIPLES_ENRICHED_FILE.exists():
        print("Enriched triples file not found. Run the pipeline first.")
    elif not NODES_CANONICALIZED_FILE.exists():
        print("Canonicalized nodes file not found. Run the pipeline first.")
    else:
        # Load data
        loader = KGLoader()
        triples_df = loader.load_triples_tsv(TRIPLES_ENRICHED_FILE)
        nodes_df = loader.load_nodes_tsv(NODES_CANONICALIZED_FILE)
        
        # Export in all formats
        exporter = KGExporter()
        export_dir = PROCESSED_DATA_DIR / "exports"
        exporter.export_all_formats(triples_df, nodes_df, export_dir)
        
        print("\nExample triple:")
        print(triples_df.head(1).to_dict('records'))
        
        print("\nExample node:")
        print(nodes_df.head(1).to_dict('records'))
