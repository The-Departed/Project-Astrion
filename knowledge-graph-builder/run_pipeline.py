"""
Knowledge Graph Builder Pipeline
Main orchestrator for WordNet-based KG construction.

This pipeline:
1. Downloads and loads WordNet
2. Builds raw triples from synsets
3. Canonicalizes entities
4. Enriches triples with descriptions
5. Generates embeddings
6. Builds FAISS index
7. Exports in multiple formats
8. Creates visualizations
"""

import argparse
import time
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.config import (
    ensure_directories,
    TRIPLES_WORDNET_FILE,
    NODES_CANONICALIZED_FILE,
    TRIPLES_ENRICHED_FILE,
    NODE_EMBEDDINGS_FILE,
    NODE_ID_MAP_FILE,
    FAISS_INDEX_FILE,
    PROCESSED_DATA_DIR
)
from src.wordnet_loader import WordNetLoader
from src.triple_builder import TripleBuilder
from src.entity_resolution import EntityResolver
from src.enricher import TripleEnricher, NodeTextGenerator
from src.embedder import NodeEmbedder
from src.indexer import KGIndexer
from src.exporter import KGExporter, KGLoader
from src.visualizer import GraphVisualizer
from src.provenance import QualityMetrics


class KGPipeline:
    """Main pipeline orchestrator."""
    
    def __init__(self, verbose: bool = True):
        """
        Initialize pipeline.
        
        Args:
            verbose: Whether to print detailed progress
        """
        self.verbose = verbose
        self.metrics = QualityMetrics()
        
        # Data storage
        self.wordnet_loader = None
        self.entity_resolver = None
        self.triples_df = None
        self.enriched_df = None
        self.nodes_df = None
        self.node_texts = None
        self.embedder = None
        self.indexer = None
    
    def log(self, message: str) -> None:
        """Print message if verbose."""
        if self.verbose:
            print(message)
    
    def run_stage(self, stage_name: str, func, *args, **kwargs):
        """
        Run a pipeline stage with timing and metrics.
        
        Args:
            stage_name: Name of the stage
            func: Function to execute
            *args, **kwargs: Arguments for the function
        
        Returns:
            Result from function
        """
        self.log(f"\n{'='*60}")
        self.log(f"STAGE: {stage_name}")
        self.log(f"{'='*60}")
        
        start_time = time.time()
        result = func(*args, **kwargs)
        duration = time.time() - start_time
        
        self.log(f"\n✓ {stage_name} completed in {duration:.2f} seconds")
        
        return result, duration
    
    def stage_1_load_wordnet(self) -> float:
        """Stage 1: Load WordNet data."""
        def load():
            self.wordnet_loader = WordNetLoader()
            synsets = self.wordnet_loader.load_all_synsets()
            
            # Print statistics
            if self.verbose:
                stats = self.wordnet_loader.get_statistics()
                self.log("\nWordNet Statistics:")
                for key, value in stats.items():
                    if key != "pos_counts":
                        self.log(f"  {key}: {value}")
            
            return synsets
        
        synsets, duration = self.run_stage("1. Load WordNet", load)
        
        self.metrics.record_stage_metrics(
            "wordnet_loading",
            input_count=0,
            output_count=len(synsets),
            duration_seconds=duration
        )
        
        return duration
    
    def stage_2_build_triples(self) -> float:
        """Stage 2: Build triples from synsets."""
        def build():
            builder = TripleBuilder(self.wordnet_loader)
            triples = builder.build_all_triples()
            builder.save_triples(TRIPLES_WORDNET_FILE)
            
            # Load as DataFrame
            self.triples_df = builder.to_dataframe()
            
            # Print statistics
            if self.verbose:
                stats = builder.get_statistics()
                self.log("\nTriple Statistics:")
                for key, value in stats.items():
                    if key != "predicate_counts":
                        self.log(f"  {key}: {value}")
            
            return triples
        
        triples, duration = self.run_stage("2. Build Triples", build)
        
        self.metrics.record_stage_metrics(
            "triple_building",
            input_count=len(self.wordnet_loader.synsets),
            output_count=len(triples),
            duration_seconds=duration
        )
        
        return duration
    
    def stage_3_canonicalize_entities(self) -> float:
        """Stage 3: Entity resolution and canonicalization."""
        def canonicalize():
            self.entity_resolver = EntityResolver(self.wordnet_loader)
            canonical_nodes = self.entity_resolver.resolve_entities()
            self.entity_resolver.save_canonical_nodes(NODES_CANONICALIZED_FILE)
            
            # Load as DataFrame
            self.nodes_df = self.entity_resolver.to_dataframe()
            
            # Print statistics
            if self.verbose:
                stats = self.entity_resolver.get_statistics()
                self.log("\nEntity Resolution Statistics:")
                for key, value in stats.items():
                    if key != "pos_distribution":
                        self.log(f"  {key}: {value}")
            
            return canonical_nodes
        
        nodes, duration = self.run_stage("3. Canonicalize Entities", canonicalize)
        
        self.metrics.record_stage_metrics(
            "entity_resolution",
            input_count=len(self.wordnet_loader.synsets),
            output_count=len(nodes),
            duration_seconds=duration
        )
        
        return duration
    
    def stage_4_enrich_triples(self) -> float:
        """Stage 4: Enrich triples with canonical IDs and descriptions."""
        def enrich():
            enricher = TripleEnricher(self.entity_resolver)
            self.enriched_df = enricher.enrich_triples(self.triples_df)
            enricher.save_enriched_triples(self.enriched_df, TRIPLES_ENRICHED_FILE)
            
            # Generate node texts for embedding
            text_generator = NodeTextGenerator(self.entity_resolver)
            self.node_texts = text_generator.generate_node_texts()
            text_generator.save_node_texts(
                self.node_texts,
                PROCESSED_DATA_DIR / "node_texts.json"
            )
            
            return self.enriched_df
        
        enriched, duration = self.run_stage("4. Enrich Triples", enrich)
        
        final_df = enriched.drop_duplicates(subset=['canonical_subject', 'canonical_predicate', 'canonical_object'])
        
        self.metrics.record_stage_metrics(
            "enrichment",
            input_count=len(self.triples_df),
            output_count=len(final_df),
            duration_seconds=duration
        )
        
        return duration
    
    def stage_5_generate_embeddings(self) -> float:
        """Stage 5: Generate embeddings for nodes."""
        def embed():
            self.embedder = NodeEmbedder()
            self.embedder.embed_nodes(self.node_texts, show_progress=True)
            self.embedder.save_embeddings(NODE_EMBEDDINGS_FILE, NODE_ID_MAP_FILE)
            
            return self.embedder.embeddings
        
        embeddings, duration = self.run_stage("5. Generate Embeddings", embed)
        
        self.metrics.record_stage_metrics(
            "embedding_generation",
            input_count=len(self.node_texts),
            output_count=len(embeddings),
            duration_seconds=duration
        )
        
        return duration
    
    def stage_6_build_index(self) -> float:
        """Stage 6: Build FAISS index."""
        def build_idx():
            self.indexer = KGIndexer()
            self.indexer.build_from_embedder(self.embedder, index_type="Flat")
            self.indexer.save_index(
                FAISS_INDEX_FILE,
                PROCESSED_DATA_DIR / "faiss_index_metadata.json"
            )
            
            # Print statistics
            if self.verbose:
                stats = self.indexer.get_statistics()
                self.log("\nIndex Statistics:")
                for key, value in stats.items():
                    self.log(f"  {key}: {value}")
            
            return self.indexer
        
        indexer, duration = self.run_stage("6. Build FAISS Index", build_idx)
        
        self.metrics.record_stage_metrics(
            "indexing",
            input_count=len(self.embedder.embeddings),
            output_count=self.indexer.index.ntotal,
            duration_seconds=duration
        )
        
        return duration
    
    def stage_7_export_data(self) -> float:
        """Stage 7: Export in multiple formats."""
        def export():
            exporter = KGExporter()
            export_dir = PROCESSED_DATA_DIR / "exports"
            exporter.export_all_formats(
                self.enriched_df,
                self.nodes_df,
                export_dir
            )
            return export_dir
        
        export_dir, duration = self.run_stage("7. Export Data", export)
        
        self.metrics.record_stage_metrics(
            "export",
            input_count=len(self.enriched_df),
            output_count=len(self.enriched_df),
            duration_seconds=duration
        )
        
        return duration
    
    def stage_8_visualize(self) -> float:
        """Stage 8: Create visualizations."""
        def visualize():
            viz = GraphVisualizer(self.enriched_df, self.nodes_df)
            viz_dir = PROCESSED_DATA_DIR / "visualizations"
            viz_dir.mkdir(exist_ok=True)
            
            # Create plots
            viz.plot_predicate_distribution(str(viz_dir / "predicate_distribution.png"))
            viz.plot_degree_distribution(str(viz_dir / "degree_distribution.png"))
            
            # Create sample subgraph
            if len(self.enriched_df) > 0:
                sample_node = self.enriched_df['subject'].value_counts().index[0]
                viz.show_subgraph(
                    sample_node,
                    depth=2,
                    output_path=str(viz_dir / "sample_subgraph.html"),
                    max_nodes=50
                )
            
            # Print statistics
            if self.verbose:
                stats = viz.get_graph_statistics()
                self.log("\nGraph Statistics:")
                for key, value in stats.items():
                    self.log(f"  {key}: {value}")
            
            return viz_dir
        
        viz_dir, duration = self.run_stage("8. Create Visualizations", visualize)
        
        return duration
    
    def run_full_pipeline(self) -> None:
        """Run the complete KG construction pipeline."""
        self.log("="*60)
        self.log("KNOWLEDGE GRAPH BUILDER - WordNet Edition")
        self.log("="*60)
        
        # Ensure directories exist
        ensure_directories()
        
        total_start = time.time()
        
        # Run all stages
        self.stage_1_load_wordnet()
        self.stage_2_build_triples()
        self.stage_3_canonicalize_entities()
        self.stage_4_enrich_triples()
        self.stage_5_generate_embeddings()
        self.stage_6_build_index()
        self.stage_7_export_data()
        self.stage_8_visualize()
        
        total_duration = time.time() - total_start
        
        # Save metrics
        self.metrics.save_metrics(PROCESSED_DATA_DIR / "pipeline_metrics.json")
        
        # Final summary
        self.log(f"\n{'='*60}")
        self.log("PIPELINE COMPLETED SUCCESSFULLY")
        self.log(f"{'='*60}")
        self.log(f"Total duration: {total_duration:.2f} seconds ({total_duration/60:.2f} minutes)")
        self.log(f"\nFinal outputs:")
        self.log(f"  - Triples: {TRIPLES_ENRICHED_FILE}")
        self.log(f"  - Nodes: {NODES_CANONICALIZED_FILE}")
        self.log(f"  - Embeddings: {NODE_EMBEDDINGS_FILE}")
        self.log(f"  - FAISS Index: {FAISS_INDEX_FILE}")
        self.log(f"  - Exports: {PROCESSED_DATA_DIR / 'exports'}")
        self.log(f"  - Visualizations: {PROCESSED_DATA_DIR / 'visualizations'}")
        self.log(f"  - Metrics: {PROCESSED_DATA_DIR / 'pipeline_metrics.json'}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Build a Knowledge Graph from WordNet"
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose output'
    )
    parser.add_argument(
        '--stage',
        type=int,
        choices=range(1, 9),
        help='Run a specific stage only (1-8)'
    )
    
    args = parser.parse_args()
    
    # Create and run pipeline
    pipeline = KGPipeline(verbose=args.verbose)
    
    if args.stage:
        # Run specific stage
        stage_map = {
            1: pipeline.stage_1_load_wordnet,
            2: pipeline.stage_2_build_triples,
            3: pipeline.stage_3_canonicalize_entities,
            4: pipeline.stage_4_enrich_triples,
            5: pipeline.stage_5_generate_embeddings,
            6: pipeline.stage_6_build_index,
            7: pipeline.stage_7_export_data,
            8: pipeline.stage_8_visualize
        }
        
        # Load prerequisites if needed
        if args.stage > 1:
            print("Note: Some stages require previous stages to be completed.")
        
        stage_map[args.stage]()
    else:
        # Run full pipeline
        pipeline.run_full_pipeline()


if __name__ == "__main__":
    main()
