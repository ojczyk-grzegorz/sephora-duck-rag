from pathlib import Path
from time import perf_counter_ns

import duckdb

from sephora_duck_rag.utils.logs import get_logger

logger = get_logger()


def ingest_db_bronze(con: duckdb.DuckDBPyConnection, dataset_path: str) -> None:
    logger.info("Ingesting bronze layer: products.")
    path_products = Path(dataset_path) / "product_info.csv"
    start = perf_counter_ns()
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
    end = perf_counter_ns()
    logger.info(f"Ingested bronze layer: products, {(end - start) / 1e9:.3f}s.")

    logger.info("Ingesting bronze layer: reviews.")
    path_reviews = Path(dataset_path) / "reviews*.csv"
    start = perf_counter_ns()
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
    end = perf_counter_ns()
    logger.info(f"Ingested bronze layer: reviews, {(end - start) / 1e9:.3f}s.")
