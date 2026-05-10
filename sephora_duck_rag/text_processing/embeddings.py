from contextlib import suppress
from time import perf_counter_ns

import duckdb
from sentence_transformers import SentenceTransformer

from sephora_duck_rag.utils.logs import get_logger

logger = get_logger()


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
