# Neo4j Import Guide

## Files to Upload
1.  `data/processed/nodes_canonicalized.tsv` (Nodes)
2.  `data/processed/triples_enriched.tsv` (Relationships)

## Method 1: Cypher (LOAD CSV)
*Requires APOC plugin.*

1.  **Copy files** to the `import` directory of your Neo4j database.
2.  **Create Constraints**:
    ```cypher
    CREATE CONSTRAINT unique_node_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE;
    ```
3.  **Import Nodes**:
    ```cypher
    LOAD CSV WITH HEADERS FROM 'file:///nodes_canonicalized.tsv' AS row FIELDTERMINATOR '\t'
    CALL {
        WITH row
        MERGE (n:Entity {id: row.canonical_id})
        SET n.definition = row.definition,
            n.pos_tag = row.pos_tag,
            n.aliases = apoc.convert.fromJsonList(row.aliases)
    } IN TRANSACTIONS OF 1000 ROWS;
    ```
4.  **Import Relationships**:
    ```cypher
    LOAD CSV WITH HEADERS FROM 'file:///triples_enriched.tsv' AS row FIELDTERMINATOR '\t'
    CALL {
        WITH row
        MATCH (s:Entity {id: row.subject})
        MATCH (o:Entity {id: row.object})
        CALL apoc.create.relationship(s, row.predicate, {
            confidence: toFloat(row.confidence),
            source: row.source
        }, o) YIELD rel
        RETURN count(rel)
    } IN TRANSACTIONS OF 1000 ROWS;
    ```

## Method 2: Bulk Import (neo4j-admin)
*Faster for millions of nodes.*

You must rename columns to match Neo4j's expectations:
*   Nodes: `canonical_id` -> `:ID`
*   Triples: `subject` -> `:START_ID`, `object` -> `:END_ID`, `predicate` -> `:TYPE`

Command:
```bash
neo4j-admin database import full \
    --nodes=Entity="nodes_canonicalized.tsv" \
    --relationships="triples_enriched.tsv" \
    --delimiter="\t" \
    neo4j
```
