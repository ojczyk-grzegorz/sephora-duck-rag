import logging
import os
from contextlib import suppress
from pathlib import Path
from time import perf_counter_ns
from typing import Callable

import duckdb
import kagglehub

from sephora_duck_rag.embeddings import embed_text
from utils.settings import get_settings
from utils.models import TableNames


settings = get_settings()
logger = logging.getLogger(settings.logger_name)

def ingestion_timer(table_name: str):
    def decorator(func: Callable):
        def wrapper(*args, **kwargs):
            logger.info(f"Processing table: {table_name}.")
            start = perf_counter_ns()
            result = func(*args, **kwargs)
            end = perf_counter_ns()
            logger.info(f"Processed table: {table_name}, {(end - start) / 1e9:.3f}s.")
            return result
        return wrapper
    return decorator


def download_dataset(dataset_name: str, path_dataset: Path) -> None:
    logger.info("Downloading dataset.")
    os.makedirs(path_dataset, exist_ok=True)
    
    if not os.listdir(path_dataset):
        start = perf_counter_ns()
        kagglehub.dataset_download(dataset_name, output_dir=path_dataset)
        end = perf_counter_ns()
        logger.info(f"Dataset downloaded, {(end - start) / 1e9:.3f}s.")
    else:
        logger.info("Dataset already exists, skipping download.")


@ingestion_timer(TableNames.BRONZE_PRODUCTS)
def ingest_db_bronze_products(con: duckdb.DuckDBPyConnection, path_products: Path) -> None:
    products_bronze: duckdb.DuckDBPyRelation = con.read_csv(path_products, header=True, delim=',')
    products_bronze.to_table(con, TableNames.BRONZE_PRODUCTS, overwrite=True)


@ingestion_timer(TableNames.BRONZE_REVIEWS)
def ingest_db_bronze_reviews(con: duckdb.DuckDBPyConnection, path_reviews: Path) -> None:
    reviews_bronze: duckdb.DuckDBPyRelation = con.read_csv(path_reviews, header=True, delim=',')
    reviews_bronze.to_table(con, TableNames.BRONZE_REVIEWS, overwrite=True)

@ingestion_timer(TableNames.SILVER_PRODUCTS)
def ingest_db_silver(con: duckdb.DuckDBPyConnection) -> None:
    logger.info("Ingesting silver layer: products.")
    start = perf_counter_ns()

    silver_products = con.sql("""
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
    silver_products.to_table(con, TableNames.SILVER_PRODUCTS, overwrite=True)

    end = perf_counter_ns()
    logger.info(f"Ingested silver layer: products, {(end - start) / 1e9:.3f}s.")

    logger.info("Ingesting silver layer: reviews.")
    start = perf_counter_ns()
    con.sql("CREATE SEQUENCE IF NOT EXISTS reviews_seq START 1;")
    con.execute("""
            SELECT
                nextval('reviews_seq') AS review_id,
                * EXCLUDE (is_recommended, column00),
                CAST(is_recommended AS BOOLEAN) AS is_recommended
            FROM bronze_reviews;
    """)
    end = perf_counter_ns()
    logger.info(f"Ingested silver layer: reviews, {(end - start) / 1e9:.3f}s.")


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


def create_fts_index(con: duckdb.DuckDBPyConnection) -> None:
    logger.info("Creating full-text-search index on gold_product_reviews.")
    start = perf_counter_ns()
    con.execute("""
        INSTALL fts;
        LOAD fts;

        PRAGMA create_fts_index(
            'gold_product_reviews',         -- table
            'review_id',                    -- document id column
            'review_title', 'review_text'   -- columns to index
        );
    """)
    end = perf_counter_ns()
    logger.info(
        f"Created full-text-search index on gold_product_reviews, {(end - start) / 1e9:.3f}s."
    )


def create_embeddings(con: duckdb.DuckDBPyConnection) -> None:
    logger.info("Getting embeddings model.")
    start = perf_counter_ns()

    with suppress(duckdb.NotImplementedException):
        con.create_function(
            "embed_text",
            embed_text,
            [str],
            list[float],
        )

    end = perf_counter_ns()
    logger.info(
        f"Got embeddings model, created UDF: embed_text, {(end - start) / 1e9:.3f}s."
    )

    # Embedding only small subset of data due to time & compute constraints
    logger.info("Ingesting embeddings table: gold_product_reviews_embeddings.")
    start = perf_counter_ns()
    con.execute(f"""
        INSTALL vss;
        LOAD vss;

        SET hnsw_enable_experimental_persistence = TRUE;

        CREATE OR REPLACE TABLE gold_product_reviews_embeddings AS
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
    end = perf_counter_ns()
    logger.info(
        f"Ingested rag table: gold_product_reviews_embeddings, {(end - start) / 1e9:.3f}s."
    )
