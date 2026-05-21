import duckdb

from sephora_duck_rag.utils.models import TableNames
from sephora_duck_rag.utils.settings import get_settings

settings = get_settings()


def drop_table_if_exists(con: duckdb.DuckDBPyConnection, table_name: str) -> None:
    con.sql(f"DROP TABLE IF EXISTS {table_name}")


def transform_products_bronze_to_silver(
    con: duckdb.DuckDBPyConnection,
) -> duckdb.DuckDBPyRelation:
    return con.sql(f"""
        SELECT
            product_id
            ,product_name
            ,brand_id
            ,brand_name
            ,price_usd
            ,primary_category
            ,secondary_category
            ,tertiary_category
            ,sephora_exclusive
            ,highlights
            ,split(ingredients, '|') AS ingredients
        FROM {TableNames.BRONZE_PRODUCTS};
    """)


def transform_reviews_bronze_to_silver(
    con: duckdb.DuckDBPyConnection,
) -> duckdb.DuckDBPyRelation:
    con.sql("CREATE SEQUENCE IF NOT EXISTS reviews_seq START 1;")
    return con.sql(f"""
        SELECT
            nextval('reviews_seq') AS review_id,
            * EXCLUDE (is_recommended, column00),
            CAST(is_recommended AS BOOLEAN) AS is_recommended
        FROM {TableNames.BRONZE_REVIEWS};
    """)


def transform_silver_to_gold(con: duckdb.DuckDBPyConnection) -> duckdb.DuckDBPyRelation:
    return con.sql("""
        SELECT
            r.review_id
            ,p.product_id
            ,p.product_name
            ,p.brand_id
            ,p.brand_name
            ,p.price_usd
            ,p.primary_category
            ,p.secondary_category
            ,p.tertiary_category
            ,p.sephora_exclusive
            ,p.highlights
            ,r.rating
            ,r.is_recommended
            ,r.submission_time
            ,r.review_title
            ,r.review_text
        FROM silver_products p
        JOIN silver_reviews r
            ON r.product_id = p.product_id;
    """)


def transform_gold_to_embeddings_subset(
    con: duckdb.DuckDBPyConnection,
) -> duckdb.DuckDBPyRelation:
    return con.sql(f"""
        INSTALL vss;
        LOAD vss;

        SET hnsw_enable_experimental_persistence = TRUE;

        WITH subset AS (
            SELECT
                product_id
            FROM gold_product_reviews
            GROUP BY product_id
            HAVING (
                count(product_id) <= 50
                AND count(product_id) >= 30
                AND min(rating) = 1
                AND max(rating) = 5
                AND abs(avg(rating) - 2.5) <= 1
            )
            LIMIT 10
        )
        SELECT
            *
            ,embed_text(review_title)::FLOAT[{settings.transformer_embed_dim}] AS review_title_embedding
            ,embed_text(review_text)::FLOAT[{settings.transformer_embed_dim}] AS review_text_embedding
        FROM gold_product_reviews gpr
        JOIN subset s ON s.product_id = gpr.product_id;
    """)
