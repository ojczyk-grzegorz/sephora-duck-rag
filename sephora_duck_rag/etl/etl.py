import os
from contextlib import suppress
from pathlib import Path

import duckdb
import kagglehub

from sephora_duck_rag.etl.utils.transformations import (
    drop_table_if_exists,
    transform_gold_to_embeddings_subset,
    transform_products_bronze_to_silver,
    transform_reviews_bronze_to_silver,
    transform_silver_to_gold,
)
from sephora_duck_rag.utils.embeddings import embed_text
from sephora_duck_rag.utils.logs import get_logger, processing_timer
from sephora_duck_rag.utils.models import TableFunctionNames, TableNames
from sephora_duck_rag.utils.settings import get_settings

settings = get_settings()
logger = get_logger()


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
        path_products, header=True, delimiter=","
    )
    drop_table_if_exists(con, TableNames.BRONZE_PRODUCTS)
    products_bronze.to_table(TableNames.BRONZE_PRODUCTS)


@processing_timer(TableNames.BRONZE_REVIEWS)
def ingest_db_bronze_reviews(
    con: duckdb.DuckDBPyConnection, path_reviews: Path
) -> None:
    reviews_bronze: duckdb.DuckDBPyRelation = con.read_csv(
        path_reviews, header=True, delimiter=","
    )
    drop_table_if_exists(con, TableNames.BRONZE_REVIEWS)
    reviews_bronze.to_table(TableNames.BRONZE_REVIEWS)


@processing_timer(TableNames.SILVER_PRODUCTS)
def ingest_db_silver_products(con: duckdb.DuckDBPyConnection) -> None:
    silver_products = transform_products_bronze_to_silver(con)
    drop_table_if_exists(con, TableNames.SILVER_PRODUCTS)
    silver_products.to_table(TableNames.SILVER_PRODUCTS)


@processing_timer(TableNames.SILVER_REVIEWS)
def ingest_db_silver_reviews(con: duckdb.DuckDBPyConnection) -> None:
    silver_reviews = transform_reviews_bronze_to_silver(con)
    drop_table_if_exists(con, TableNames.SILVER_REVIEWS)
    silver_reviews.to_table(TableNames.SILVER_REVIEWS)


@processing_timer(TableNames.GOLD_PRODUCT_REVIEWS)
def ingest_db_gold(con: duckdb.DuckDBPyConnection) -> None:
    gold_product_reviews = transform_silver_to_gold(con)
    drop_table_if_exists(con, TableNames.GOLD_PRODUCT_REVIEWS)
    gold_product_reviews.to_table(TableNames.GOLD_PRODUCT_REVIEWS)


@processing_timer(f"{TableNames.GOLD_PRODUCT_REVIEWS} fts index")
def create_fts_index(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("INSTALL fts; LOAD fts;")
    con.execute(f"""
        PRAGMA create_fts_index(
            '{TableNames.GOLD_PRODUCT_REVIEWS}',         -- table
            'review_id',                    -- document id column
            'review_title', 'review_text',  -- columns to index
            overwrite=1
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
    drop_table_if_exists(con, TableNames.GOLD_PRODUCT_REVIEWS_EMBEDDINGS)
    gold_product_reviews_embeddings.to_table(TableNames.GOLD_PRODUCT_REVIEWS_EMBEDDINGS)
