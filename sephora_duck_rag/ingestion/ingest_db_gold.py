from time import perf_counter_ns

import duckdb

from sephora_duck_rag.utils.logs import get_logger

logger = get_logger()


def ingest_db_gold(con: duckdb.DuckDBPyConnection) -> None:
    logger.info("Ingesting gold layer: product_reviews.")
    start = perf_counter_ns()
    con.execute("""
        CREATE OR REPLACE TABLE gold_product_reviews AS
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
    end = perf_counter_ns()
    logger.info(f"Ingested gold layer: product_reviews, {(end - start) / 1e9:.3f}s.")
