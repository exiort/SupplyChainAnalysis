import duckdb
import sys



FILINGS_DB:str = ""      #"sec-filings.db"
INFERENCED_DB:str = ""   #"inferenced.db"
NODES_OUT:str = ""       #"nodes.parquet"
EDGES_OUT:str = ""       #"edges.parquet"
NODES_OUT_CSV:str = ""   #"nodes.csv"
EDGES_OUT_CSV:str = ""   #"edges.csv"

NODES_SQL:str = f"""
COPY (
    SELECT
        n.node_uuid AS node_uuid,
        COALESCE(
            list(DISTINCT na.name) FILTER (WHERE na.name IS NOT NULL),
            []
        ) AS aliases
    FROM inferenced.nodes n
    LEFT JOIN inferenced.node_aliases na ON n.node_uuid = na.node_uuid
    GROUP BY n.node_uuid
    ORDER BY n.node_uuid
) TO '{NODES_OUT}' (FORMAT PARQUET);
"""


EDGES_SQL:str = f"""
COPY (
    SELECT
        e.id                            AS edge_id,
        e.source_entity_uuid            AS source_entity_uuid,
        e.target_entity_uuid            AS target_entity_uuid,
        e.relation_type                 AS relation_type,
        e.exact_quote                   AS exact_quote,
 
        f.form_type                     AS form_type,
        TRY_CAST(f.filed_date AS DATE)  AS filed_date,
        TRY_CAST(f.period     AS DATE)  AS period,
        s.item_key                      AS item_key,
 
        e.chunk_id                      AS prov_chunk_id,
        e.section_id                    AS prov_section_id,
        e.filing_id                     AS prov_filing_id
    FROM inferenced.edges e
    LEFT JOIN sec_filings.filings  f ON e.filing_id  = f.id
    LEFT JOIN sec_filings.sections s ON e.section_id = s.id
    ORDER BY e.id
) TO '{EDGES_OUT}' (FORMAT PARQUET);
"""


conn:duckdb.DuckDBPyConnection = duckdb.connect()
try:
    conn.execute("INSTALL sqlite;")
    conn.execute("LOAD sqlite;")
except Exception as e:
    print("DUCKDB, SQLITE extension couldnt installed")
    print(e)
    
    sys.exit(1)

conn.execute(f"ATTACH '{INFERENCED_DB}' AS inferenced (TYPE SQLITE, READ_ONLY);")
conn.execute(f"ATTACH '{FILINGS_DB}' AS sec_filings (TYPE SQLITE, READ_ONLY);")


conn.execute(NODES_SQL)
conn.execute(EDGES_SQL)

conn.close()

duckdb.sql(f"COPY '{NODES_OUT}' TO '{NODES_OUT_CSV}' (HEADER)")
duckdb.sql(f"COPY '{EDGES_OUT}' TO '{EDGES_OUT_CSV}' (HEADER)")
