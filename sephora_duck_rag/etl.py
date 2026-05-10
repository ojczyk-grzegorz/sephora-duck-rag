import logging
import os
from contextlib import suppress
from pathlib import Path
from time import perf_counter_ns

import duckdb
import kagglehub
from sentence_transformers import SentenceTransformer

from sephora_duck_rag.utils.settings import get_settings

settings = get_settings()
logger = logging.getLogger(settings.logger_name)


def download_dataset(dataset_name: str, dataset_path: str) -> None:
    logger.info("Downloading dataset.")
    os.makedirs(dataset_path, exist_ok=True)
    if not os.listdir(dataset_path):
        start = perf_counter_ns()
        kagglehub.dataset_download(dataset_name, output_dir=dataset_path)
        end = perf_counter_ns()
        logger.info(f"Dataset downloaded, {(end - start) / 1e9:.3f}s.")
    else:
        logger.info("Dataset already exists, skipping download.")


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
    model = SentenceTransformer("mixedbread-ai/mxbai-embed-large-v1", device="cpu")

    def embed_text(text):
        return model.encode(text).tolist()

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
    con.execute("""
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
                ,embed_text(review_title)::FLOAT[1024] AS review_title_embedding
                ,embed_text(review_text)::FLOAT[1024] AS review_text_embedding
            FROM gold_product_reviews gpr
            JOIN subset s ON s.product_id = gpr.product_id;
    """)
    end = perf_counter_ns()
    logger.info(
        f"Ingested rag table: gold_product_reviews_embeddings, {(end - start) / 1e9:.3f}s."
    )
