"""
Provenance Module.
Tracks metadata, provenance, and lineage information for knowledge graph elements.
"""

from typing import Dict, Any
from datetime import datetime
import json
from dataclasses import dataclass, asdict

from .config import PROVENANCE_INFO


@dataclass
class ProvenanceRecord:
    """Represents provenance information for a KG element."""
    source: str
    extraction_method: str
    version: str
    timestamp: str
    pipeline_version: str
    confidence: float = 1.0
    additional_metadata: Dict[str, Any] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        data = asdict(self)
        if self.additional_metadata:
            data.update(self.additional_metadata)
        return data
    
    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict())


class ProvenanceTracker:
    """Tracks and manages provenance information."""
    
    def __init__(self):
        """Initialize provenance tracker."""
        self.base_provenance = PROVENANCE_INFO.copy()
    
    def create_record(self, 
                     confidence: float = 1.0,
                     **additional_metadata) -> ProvenanceRecord:
        """
        Create a provenance record.
        
        Args:
            confidence: Confidence score for the data
            **additional_metadata: Additional metadata fields
        
        Returns:
            ProvenanceRecord object
        """
        return ProvenanceRecord(
            source=self.base_provenance['source'],
            extraction_method=self.base_provenance['extraction_method'],
            version=self.base_provenance['version'],
            timestamp=datetime.utcnow().isoformat(),
            pipeline_version=self.base_provenance['pipeline_version'],
            confidence=confidence,
            additional_metadata=additional_metadata if additional_metadata else None
        )
    
    def create_metadata_json(self,
                            confidence: float = 1.0,
                            **additional_metadata) -> str:
        """
        Create metadata JSON string.
        
        Args:
            confidence: Confidence score
            **additional_metadata: Additional metadata fields
        
        Returns:
            JSON string with metadata
        """
        record = self.create_record(confidence, **additional_metadata)
        return record.to_json()
    
    def update_metadata(self, 
                       existing_metadata: str,
                       **updates) -> str:
        """
        Update existing metadata JSON with new fields.
        
        Args:
            existing_metadata: Existing metadata JSON string
            **updates: Fields to update
        
        Returns:
            Updated metadata JSON string
        """
        try:
            metadata = json.loads(existing_metadata)
        except (json.JSONDecodeError, TypeError):
            metadata = {}
        
        metadata.update(updates)
        metadata['last_updated'] = datetime.utcnow().isoformat()
        
        return json.dumps(metadata)
    
    def validate_metadata(self, metadata: Dict[str, Any]) -> bool:
        """
        Validate that metadata contains required fields.
        
        Args:
            metadata: Metadata dictionary
        
        Returns:
            True if valid
        """
        required_fields = ['source', 'extraction_method', 'timestamp']
        return all(field in metadata for field in required_fields)


class LineageTracker:
    """Tracks transformation lineage for KG elements."""
    
    def __init__(self):
        """Initialize lineage tracker."""
        self.transformations: list = []
    
    def add_transformation(self,
                          operation: str,
                          description: str,
                          input_ids: list = None,
                          output_ids: list = None,
                          parameters: Dict = None) -> Dict:
        """
        Record a transformation operation.
        
        Args:
            operation: Name of the operation
            description: Description of what was done
            input_ids: IDs of input elements
            output_ids: IDs of output elements
            parameters: Operation parameters
        
        Returns:
            Transformation record
        """
        transformation = {
            'operation': operation,
            'description': description,
            'timestamp': datetime.utcnow().isoformat(),
            'input_ids': input_ids or [],
            'output_ids': output_ids or [],
            'parameters': parameters or {}
        }
        
        self.transformations.append(transformation)
        return transformation
    
    def get_lineage(self, element_id: str) -> list:
        """
        Get lineage for a specific element.
        
        Args:
            element_id: Element ID
        
        Returns:
            List of transformations involving this element
        """
        lineage = []
        for trans in self.transformations:
            if (element_id in trans.get('input_ids', []) or 
                element_id in trans.get('output_ids', [])):
                lineage.append(trans)
        return lineage
    
    def save_lineage(self, output_path) -> None:
        """
        Save lineage information to JSON file.
        
        Args:
            output_path: Path to save lineage data
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.transformations, f, indent=2)
        
        print(f"✓ Saved lineage information to {output_path}")


class QualityMetrics:
    """Tracks quality metrics for KG construction."""
    
    def __init__(self):
        """Initialize quality metrics tracker."""
        self.metrics = {}
    
    def record_stage_metrics(self,
                            stage_name: str,
                            input_count: int,
                            output_count: int,
                            duration_seconds: float = None,
                            **additional_metrics) -> None:
        """
        Record metrics for a pipeline stage.
        
        Args:
            stage_name: Name of the pipeline stage
            input_count: Number of input elements
            output_count: Number of output elements
            duration_seconds: Processing time in seconds
            **additional_metrics: Additional metric values
        """
        self.metrics[stage_name] = {
            'input_count': input_count,
            'output_count': output_count,
            'retention_rate': output_count / input_count if input_count > 0 else 0,
            'duration_seconds': duration_seconds,
            'timestamp': datetime.utcnow().isoformat(),
            **additional_metrics
        }
    
    def get_metrics_summary(self) -> Dict:
        """
        Get summary of all metrics.
        
        Returns:
            Dictionary with metrics summary
        """
        summary = {
            'total_stages': len(self.metrics),
            'stages': self.metrics,
            'total_duration': sum(
                m.get('duration_seconds', 0) for m in self.metrics.values()
            )
        }
        return summary
    
    def save_metrics(self, output_path) -> None:
        """
        Save quality metrics to JSON file.
        
        Args:
            output_path: Path to save metrics
        """
        summary = self.get_metrics_summary()
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
        
        print(f"✓ Saved quality metrics to {output_path}")


if __name__ == "__main__":
    # Test provenance tracking
    tracker = ProvenanceTracker()
    
    print("Provenance Record Example:")
    record = tracker.create_record(
        confidence=0.95,
        synset_name="dog.n.01",
        pos="n"
    )
    print(json.dumps(record.to_dict(), indent=2))
    
    # Test lineage tracking
    print("\nLineage Tracking Example:")
    lineage = LineageTracker()
    lineage.add_transformation(
        operation="canonicalization",
        description="Merged 3 synsets into 1 canonical node",
        input_ids=["wn:dog.n.01", "wn:dog.n.02", "wn:dog.n.03"],
        output_ids=["cn:dog_n"],
        parameters={"merge_strategy": "primary_lemma"}
    )
    
    print(json.dumps(lineage.transformations, indent=2))
    
    # Test quality metrics
    print("\nQuality Metrics Example:")
    metrics = QualityMetrics()
    metrics.record_stage_metrics(
        stage_name="triple_building",
        input_count=117659,
        output_count=534000,
        duration_seconds=45.2,
        triples_per_synset=4.5
    )
    
    print(json.dumps(metrics.get_metrics_summary(), indent=2))
