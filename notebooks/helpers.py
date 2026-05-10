import duckdb


def query_embedding(
    con: duckdb.DuckDBPyConnection,
    query_embed: list[float],
    table: str,
    select: list[str],
    column: str,
    embed_dim: int,
    limit: int = 5,
) -> duckdb.DuckDBPyRelation:
    result = con.sql(
        f"""
        SELECT
            {', '.join(select)}
        FROM {table}
        ORDER BY array_distance({column}, ?::FLOAT[{embed_dim}]) ASC
        LIMIT {limit};
    """,
        params=[query_embed],
    )

    return result
