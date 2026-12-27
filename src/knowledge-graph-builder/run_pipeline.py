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
import gc

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.config import (
    ensure_directories,
    TRIPLES_WORDNET_FILE,
    TRIPLES_FRAMENET_FILE,
    TRIPLES_FRAMENET_FILE,
    TRIPLES_ATOMIC_FILE,
    TRIPLES_CONCEPTNET_FILE,
    NODES_CANONICALIZED_FILE,
    NODES_CANONICALIZED_FILE,
    TRIPLES_ENRICHED_FILE,
    NODE_EMBEDDINGS_FILE,
    NODE_ID_MAP_FILE,
    FAISS_INDEX_FILE,
    PROCESSED_DATA_DIR
)
from src.wordnet_loader import WordNetLoader
from src.loaders.framenet_loader import FrameNetLoader
from src.loaders.atomic_loader import AtomicLoader
from src.loaders.conceptnet_loader import ConceptNetLoader
from src.triple_builder import TripleBuilder, FrameNetTripleBuilder, AtomicTripleBuilder, ConceptNetTripleBuilder
from src.entity_resolution import EntityResolver
from src.entity_merger import plan_merges, apply_to_nodes, apply_to_triples
from src.enricher import TripleEnricher, NodeTextGenerator
from src.embedder import NodeEmbedder
import torch
from src.indexer import KGIndexer
from src.exporter import KGExporter, KGLoader
from src.visualizer import GraphVisualizer
from src.provenance import QualityMetrics


class KGPipeline:
    """Main pipeline orchestrator."""
    
    def __init__(self, source: str = "all", verbose: bool = True):
        """
        Initialize pipeline.
        
        Args:
            source: Source to process ('wordnet', 'framenet', 'all')
            verbose: Whether to print detailed progress
        """
        self.source = source
        self.verbose = verbose
        self.metrics = QualityMetrics()
        
        # Data storage
        self.wordnet_loader = None
        self.wordnet_loader = None
        self.framenet_loader = None
        self.atomic_loader = None
        self.conceptnet_loader = None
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

    def stage_1_load_framenet(self) -> float:
        """Stage 1 (FrameNet): Load FrameNet data."""
        def load():
            self.framenet_loader = FrameNetLoader()
            frames = self.framenet_loader.load_all_frames()
            return frames
        
        frames, duration = self.run_stage("1. Load FrameNet", load)
        
        self.metrics.record_stage_metrics(
            "framenet_loading",
            input_count=0,
            output_count=len(frames),
            duration_seconds=duration
        )
        
        return duration

    def stage_2_build_framenet(self) -> float:
        """Stage 2 (FrameNet): Build triples from frames."""
        def build():
            builder = FrameNetTripleBuilder(self.framenet_loader)
            triples = builder.build_all_triples()
            builder.save_triples(TRIPLES_FRAMENET_FILE)
            
            # If running just FrameNet, set as main triples df?
            # Or append? For now, just save.
            if self.source == "framenet":
                self.triples_df = builder.to_dataframe()
            
            return triples
        
        triples, duration = self.run_stage("2. Build FrameNet Triples", build)
        
        self.metrics.record_stage_metrics(
            "framenet_triple_building",
            input_count=len(self.framenet_loader.frames),
            output_count=len(triples),
            duration_seconds=duration
        )
        
        return duration
        return duration
    
    def stage_1_load_atomic(self) -> float:
        """Stage 1 (ATOMIC): Load ATOMIC data."""
        def load():
            self.atomic_loader = AtomicLoader()
            events = self.atomic_loader.load_all_events()
            return events
        
        events, duration = self.run_stage("1. Load ATOMIC", load)
        
        self.metrics.record_stage_metrics(
            "atomic_loading",
            input_count=0,
            output_count=len(events),
            duration_seconds=duration
        )
        
        return duration

    def stage_2_build_atomic(self) -> float:
        """Stage 2 (ATOMIC): Build triples from events."""
        def build():
            builder = AtomicTripleBuilder(self.atomic_loader)
            triples = builder.build_all_triples()
            builder.save_triples(TRIPLES_ATOMIC_FILE)
            
            if self.source == "atomic":
                self.triples_df = builder.to_dataframe()
                
            # Clear builder memory
            del builder.triples
            del builder
            gc.collect()
            
            return triples
        
        triples, duration = self.run_stage("2. Build ATOMIC Triples", build)
        
        self.metrics.record_stage_metrics(
            "atomic_triple_building",
            input_count=len(self.atomic_loader.events),
            output_count=len(triples),
            duration_seconds=duration
        )
        
        return duration
    
    def stage_1_load_conceptnet(self) -> float:
        """Stage 1 (ConceptNet): Load ConceptNet data (dummy loader due to size)."""
        def load():
            self.conceptnet_loader = ConceptNetLoader()
            # We don't load all edges into memory, just initialize
            return []
        
        edges, duration = self.run_stage("1. Load ConceptNet", load)
        return duration
    
    def stage_2_build_conceptnet(self) -> float:
        """Stage 2 (ConceptNet): Build triples (streaming)."""
        def build():
            builder = ConceptNetTripleBuilder(self.conceptnet_loader)
            # Limit for testing/memory if needed, or remove limit for full run
            # For "run all", maybe we should be careful. 
            # Concepts: 34 million. English only might be manageable?
            # Let's set a safe limit for now? 
            # Or trust the garbage collection.
            # ConceptNet English edges count is typically > 2 million.
            triples = builder.build_all_triples(limit=None)  
            builder.save_triples(TRIPLES_CONCEPTNET_FILE)
            
            if self.source == "conceptnet":
                self.triples_df = builder.to_dataframe()
                
            # Clear memory
            del builder.triples
            del builder
            gc.collect()
            
            return triples
            
        triples, duration = self.run_stage("2. Build ConceptNet Triples", build)
        
        self.metrics.record_stage_metrics(
            "conceptnet_triple_building",
            input_count=0, # Unknown total
            output_count=len(triples),
            duration_seconds=duration
        )
        return duration
    def stage_3_canonicalize_entities(self) -> float:
        """Stage 3: Entity resolution and canonicalization."""
        def canonicalize():
            self.entity_resolver = EntityResolver(self.wordnet_loader)
            if self.framenet_loader:
                self.entity_resolver.register_framenet_loader(self.framenet_loader)
            if self.atomic_loader:
                self.entity_resolver.register_atomic_loader(self.atomic_loader)
            if self.conceptnet_loader:
                self.entity_resolver.register_conceptnet_loader(self.conceptnet_loader)
            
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
        
        input_count = 0
        if self.wordnet_loader:
            input_count += len(self.wordnet_loader.synsets)
        if self.framenet_loader:
            input_count += len(self.framenet_loader.frames)
        if self.atomic_loader:
            input_count += len(self.atomic_loader.events)
        if self.conceptnet_loader and hasattr(self.conceptnet_loader, 'nodes'):
            input_count += len(self.conceptnet_loader.nodes)
            
        self.metrics.record_stage_metrics(
            "entity_resolution",
            input_count=input_count,
            output_count=len(nodes),
            duration_seconds=duration
        )
        
        return duration
    
    def stage_4_enrich_triples(self) -> float:
        """Stage 4: Enrich triples with canonical IDs and descriptions."""
        import pandas as pd
        def enrich():
            # Reload triples if cleared for memory
            if self.triples_df is None:
                merged_path = PROCESSED_DATA_DIR / "triples_cskg_merged.tsv"
                if merged_path.exists():
                     self.log(f"Reloading triples from {merged_path} for enrichment...")
                     self.triples_df = pd.read_csv(merged_path, sep='\t')
                else:
                     self.log("Error: Triples file not found for enrichment.")
                     return pd.DataFrame()
            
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
            # Enforce GPU-only for embedding stage
            assert torch.cuda.is_available(), "CUDA is not available. Please install a CUDA-enabled PyTorch build and ensure GPU drivers are installed."
            self.embedder = NodeEmbedder(device='cuda')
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
    
    def stage_5b_merge_similar_entities(self) -> float:
        """Stage 5b: Merge near-identical nodes, link less certain ones with SameAs."""
        def merge():
            plan = plan_merges(self.nodes_df, self.enriched_df, self.embedder.embeddings)
            self.nodes_df = apply_to_nodes(self.nodes_df, plan)
            self.enriched_df = apply_to_triples(self.enriched_df, plan)
            for node_id in plan.merged_into:
                self.embedder.embeddings.pop(node_id, None)
                self.node_texts.pop(node_id, None)
            self.embedder.node_order = [n for n in self.embedder.node_order if n in self.embedder.embeddings]

            self.nodes_df.to_csv(NODES_CANONICALIZED_FILE, sep='\t', index=False, encoding='utf-8')
            TripleEnricher(self.entity_resolver).save_enriched_triples(self.enriched_df, TRIPLES_ENRICHED_FILE)
            self.embedder.save_embeddings(NODE_EMBEDDINGS_FILE, NODE_ID_MAP_FILE)
            self.log(f"  Merged {len(plan.merged_into)} nodes, added {len(plan.same_as)} SameAs candidates")
            return plan

        plan, duration = self.run_stage("5b. Merge Similar Entities", merge)
        self.metrics.record_stage_metrics(
            "entity_merging",
            input_count=len(self.nodes_df) + len(plan.merged_into),
            output_count=len(self.nodes_df),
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
    
    def stage_merge_triples(self) -> float:
        """Stage Merge: Merge triples from all sources."""
        import pandas as pd
        def merge():
            # Optimization: If running single source and triples already in memory, use them
            if self.source in ["framenet", "atomic"] and self.triples_df is not None and not self.triples_df.empty:
                self.log(f"Using {len(self.triples_df)} existing triples from memory, skipping merge reload.")
                merged_path = PROCESSED_DATA_DIR / "triples_cskg_merged.tsv"
                self.triples_df.to_csv(merged_path, sep='\t', index=False, encoding='utf-8')
                return self.triples_df

            dfs = []
            
            # WordNet
            if self.source in ["wordnet", "all"] and TRIPLES_WORDNET_FILE.exists():
                wm_df = pd.read_csv(TRIPLES_WORDNET_FILE, sep='\t')
                dfs.append(wm_df)
            
            # FrameNet
            if self.source in ["framenet", "all"] and TRIPLES_FRAMENET_FILE.exists():
                fn_df = pd.read_csv(TRIPLES_FRAMENET_FILE, sep='\t')
                dfs.append(fn_df)
                
            # ATOMIC
            if self.source in ["atomic", "all"] and TRIPLES_ATOMIC_FILE.exists():
                at_df = pd.read_csv(TRIPLES_ATOMIC_FILE, sep='\t')
                dfs.append(at_df)

            # ConceptNet
            if self.source in ["conceptnet", "all"] and TRIPLES_CONCEPTNET_FILE.exists():
                cn_df = pd.read_csv(TRIPLES_CONCEPTNET_FILE, sep='\t')
                dfs.append(cn_df)
                
            if not dfs:
                self.log("No triples files found to merge.")
                return pd.DataFrame()
                
            merged_df = pd.concat(dfs, ignore_index=True)
            num_sources = len(dfs)
            
            # Clear individual DFs
            del dfs
            gc.collect()
            
            # Save merged
            merged_path = PROCESSED_DATA_DIR / "triples_cskg_merged.tsv"
            merged_df.to_csv(merged_path, sep='\t', index=False, encoding='utf-8')
            
            self.triples_df = merged_df
            self.log(f"✓ Merged {len(merged_df)} triples from {num_sources} sources")
            
            return merged_df
            
        merged, duration = self.run_stage("Merge Triples", merge)
        return duration

    def run_full_pipeline(self) -> None:
        """Run the complete KG construction pipeline."""
        self.log("="*60)
        self.log(f"KNOWLEDGE GRAPH BUILDER - {self.source.upper()} Edition")
        self.log("="*60)
        
        # Ensure directories exist
        ensure_directories()
        
        total_start = time.time()
        
        # 1. Load Data
        if self.source in ["wordnet", "all"]:
            self.stage_1_load_wordnet()
        if self.source in ["framenet", "all"]:
            self.stage_1_load_framenet()
        if self.source in ["atomic", "all"]:
            self.stage_1_load_atomic()
            
        # 2. Build Triples
        if self.source in ["wordnet", "all"]:
            self.stage_2_build_triples()
        if self.source in ["framenet", "all"]:
            self.stage_2_build_framenet()
        if self.source in ["atomic", "all"]:
            self.stage_2_build_atomic()
        if self.source in ["conceptnet", "all"]:
            self.stage_1_load_conceptnet()
            self.stage_2_build_conceptnet()
            
        # Merge
        self.stage_merge_triples()
        
        # AGGRESSIVE MEMORY MANAGEMENT:
        # Clear triples_df from memory before running canonicalization (which is memory intensive)
        # We will reload it in Stage 4.
        if self.triples_df is not None:
             self.log("Clearing triples_df from memory to free space for canonicalization...")
             self.triples_df = None
             gc.collect()

        # Run Canonicalization (Stage 3)
        self.stage_3_canonicalize_entities()
        
        # Note: Stage 4 will reload triples_df
        self.stage_4_enrich_triples()
        self.stage_5_generate_embeddings()
        self.stage_5b_merge_similar_entities()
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


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Build a Consolidated Knowledge Graph"
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose output'
    )
    parser.add_argument(
        '--source',
        type=str,
        default='wordnet',
        choices=['wordnet', 'framenet', 'atomic', 'conceptnet', 'all'],
        help='Source to process'
    )
    parser.add_argument(
        '--all',
        action='store_true',
        help='Process all sources (equivalent to --source all)'
    )
    
    args = parser.parse_args()
    
    source = args.source
    if args.all:
        source = 'all'
    
    # Create and run pipeline
    pipeline = KGPipeline(source=source, verbose=args.verbose)
    pipeline.run_full_pipeline()


if __name__ == "__main__":
    main()
