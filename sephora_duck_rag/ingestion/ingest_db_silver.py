import duckdb

from sephora_duck_rag.utils.logs import get_logger

logger = get_logger()


def ingest_db_silver(con: duckdb.DuckDBPyConnection) -> None:
    logger.info("Ingesting silver layer: products.")
    con.sql("""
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

        SELECT * FROM silver_products LIMIT 10;
    """)
    logger.info("Ingested silver layer: products.")

    logger.info("Ingesting silver layer: reviews.")
    con.sql("""
        CREATE OR REPLACE TABLE silver_reviews AS
            SELECT
                column00 AS review_id,
                * EXCLUDE (is_recommended),
                CAST(is_recommended AS BOOLEAN) AS is_recommended
            FROM bronze_reviews;

        SELECT * FROM silver_reviews LIMIT 10;
    """)
    logger.info("Ingested silver layer: reviews.")
