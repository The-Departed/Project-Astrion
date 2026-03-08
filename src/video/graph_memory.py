class GraphMemory:
    def __init__(self, window_size=5):
        # Rolling window: e.g. last 5 fully processed temporal graphs
        self.graphs = []
        self.window_size = window_size
        
    def add_graph(self, graph_data):
        """Append G_t and cycle buffer."""
        self.graphs.append(graph_data)
        if len(self.graphs) > self.window_size:
            self.graphs.pop(0)
            
    def get_recent_graphs(self):
        return self.graphs
        
    def get_object_history(self, object_id):
        history = []
        for g in self.graphs:
            if object_id in g.get("temporal_events", {}).get("object_trajectories", {}):
                history.append(g)
        return history

    def get_temporal_context_summary(self):
        """Returns a string summary of recent transitions"""
        events = set()
        for g in self.graphs:
            if "temporal_events" in g:
                for e in g["temporal_events"].get("event_candidates", []):
                    events.add(e)
                for r in g["temporal_events"].get("relation_transitions", []):
                    events.add(r)
        return list(events)
