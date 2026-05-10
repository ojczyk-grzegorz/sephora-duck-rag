from pathlib import Path

import duckdb

from sephora_duck_rag.utils.logs import get_logger

logger = get_logger()


def ingest_db_bronze(con: duckdb.DuckDBPyConnection, dataset_path: str) -> None:
    logger.info("Ingesting bronze layer: products.")
    path_products = Path(dataset_path) / "product_info.csv"
    con.execute(
        f"""
        CREATE OR REPLACE TABLE bronze_products AS
            SELECT *
            FROM read_csv(
                '{path_products}',
                header = true,
                delim = ','
            );
        """
    )
    logger.info("Ingested bronze layer: products.")

    logger.info("Ingesting bronze layer: reviews.")
    path_reviews = Path(dataset_path) / "reviews*.csv"
    con.execute(
        f"""
        CREATE OR REPLACE TABLE bronze_reviews AS
            SELECT *
            FROM read_csv(
                '{path_reviews}',
                header = true,
                delim = ','
            );
        """
    )
    logger.info("Ingested bronze layer: reviews.")
