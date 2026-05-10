from time import perf_counter_ns

import duckdb

from sephora_duck_rag.utils.logs import get_logger

logger = get_logger()


def ingest_db_silver(con: duckdb.DuckDBPyConnection) -> None:
    logger.info("Ingesting silver layer: products.")
    start = perf_counter_ns()
    con.execute("""
        CREATE OR REPLACE TABLE silver_products AS
            SELECT
                * EXCLUDE (limited_edition, new , online_only, out_of_stock, sephora_exclusive , ingredients, highlights),
                CAST(limited_edition AS BOOLEAN) AS limited_edition,
                CAST(new AS BOOLEAN) AS new,
                CAST(online_only AS BOOLEAN) AS online_only,
                CAST(out_of_stock AS BOOLEAN) AS out_of_stock,
                CAST(sephora_exclusive AS BOOLEAN) AS sephora_exclusive,
                string_split(
                    trim(
                        replace(highlights, $$'$$, ''),
                        '[]'
                    ), ', '
                ) AS highlights,
                string_split(
                    trim(
                        replace(ingredients, $$'$$, ''),
                        '[]'
                    ), ', '
                ) AS ingredients
            FROM bronze_products;
    """)
    end = perf_counter_ns()
    logger.info(f"Ingested silver layer: products, {(end - start) / 1e9:.3f}s.")

    logger.info("Ingesting silver layer: reviews.")
    start = perf_counter_ns()
    con.execute("""
        CREATE SEQUENCE IF NOT EXISTS reviews_seq START 1;

        CREATE OR REPLACE TABLE silver_reviews AS
            SELECT
                nextval('reviews_seq') AS review_id,
                * EXCLUDE (is_recommended, column00),
                CAST(is_recommended AS BOOLEAN) AS is_recommended
            FROM bronze_reviews;
    """)
    end = perf_counter_ns()
    logger.info(f"Ingested silver layer: reviews, {(end - start) / 1e9:.3f}s.")
