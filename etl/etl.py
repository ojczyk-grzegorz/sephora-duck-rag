import logging
import os
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from time import perf_counter_ns

import duckdb
import kagglehub

from etl.utils.transformations import (
    transform_gold_to_embeddings_subset,
    transform_products_bronze_to_silver,
    transform_reviews_bronze_to_silver,
    transform_silver_to_gold,
)
from notebooks.embeddings import embed_text
from utils.models import TableFunctionNames, TableNames
from utils.settings import get_settings

settings = get_settings()
logger = logging.getLogger(settings.logger_name)


def processing_timer(table_name: str):
    def decorator(func: Callable):
        def wrapper(*args, **kwargs):
            logger.info(f"Processing: {table_name}.")
            start = perf_counter_ns()
            result = func(*args, **kwargs)
            end = perf_counter_ns()
            logger.info(f"Processed: {table_name}, {(end - start) / 1e9:.3f}s.")
            return result

        return wrapper

    return decorator


@processing_timer("dataset download")
def download_dataset(dataset_name: str, path_dataset: Path) -> None:
    os.makedirs(path_dataset, exist_ok=True)

    if not os.listdir(path_dataset):
        kagglehub.dataset_download(dataset_name, output_dir=path_dataset)
    else:
        logger.info("Dataset already exists, skipping download.")


@processing_timer(TableNames.BRONZE_PRODUCTS)
def ingest_db_bronze_products(
    con: duckdb.DuckDBPyConnection, path_products: Path
) -> None:
    products_bronze: duckdb.DuckDBPyRelation = con.read_csv(
        path_products, header=True, delim=","
    )
    products_bronze.to_table(con, TableNames.BRONZE_PRODUCTS, overwrite=True)


@processing_timer(TableNames.BRONZE_REVIEWS)
def ingest_db_bronze_reviews(
    con: duckdb.DuckDBPyConnection, path_reviews: Path
) -> None:
    reviews_bronze: duckdb.DuckDBPyRelation = con.read_csv(
        path_reviews, header=True, delim=","
    )
    reviews_bronze.to_table(con, TableNames.BRONZE_REVIEWS, overwrite=True)


@processing_timer(TableNames.SILVER_PRODUCTS)
def ingest_db_silver_products(con: duckdb.DuckDBPyConnection) -> None:
    silver_products = transform_products_bronze_to_silver(con)
    silver_products.to_table(con, TableNames.SILVER_PRODUCTS, overwrite=True)


@processing_timer(TableNames.SILVER_REVIEWS)
def ingest_db_silver_reviews(con: duckdb.DuckDBPyConnection) -> None:
    silver_reviews = transform_reviews_bronze_to_silver(con)
    silver_reviews.to_table(con, TableNames.SILVER_REVIEWS, overwrite=True)


@processing_timer(TableNames.GOLD_PRODUCT_REVIEWS)
def ingest_db_gold(con: duckdb.DuckDBPyConnection) -> None:
    gold_product_reviews = transform_silver_to_gold(con)
    gold_product_reviews.to_table(con, TableNames.GOLD_PRODUCT_REVIEWS, overwrite=True)


@processing_timer(f"{TableNames.GOLD_PRODUCT_REVIEWS} fts index")
def create_fts_index(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("""
        INSTALL fts;
        LOAD fts;

        PRAGMA create_fts_index(
            'gold_product_reviews',         -- table
            'review_id',                    -- document id column
            'review_title', 'review_text'   -- columns to index
        );
    """)


@processing_timer(TableFunctionNames.EMBED_TEXT)
def set_embedding_function(con: duckdb.DuckDBPyConnection) -> None:
    with suppress(duckdb.NotImplementedException):
        con.create_function(
            TableFunctionNames.EMBED_TEXT,
            embed_text,
            [str],
            list[float],
        )


@processing_timer(TableNames.GOLD_PRODUCT_REVIEWS_EMBEDDINGS)
def create_embeddings(con: duckdb.DuckDBPyConnection) -> None:
    # Embedding only small subset of data due to time & compute constraints
    gold_product_reviews_embeddings = transform_gold_to_embeddings_subset(con)
    gold_product_reviews_embeddings.to_table(
        con, TableNames.GOLD_PRODUCT_REVIEWS_EMBEDDINGS, overwrite=True
    )
