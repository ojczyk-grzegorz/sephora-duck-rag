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

    logger.info("Ingesting rag table: gold_product_reviews_rag.")
    start = perf_counter_ns()
    con.execute("""
        INSTALL vss;
        LOAD vss;
        SET hnsw_enable_experimental_persistence = TRUE;

        CREATE OR REPLACE TABLE gold_product_reviews_rag AS
            SELECT
                *
                ,embed_text(review_title)::FLOAT[1024] AS review_title_embedding
                ,embed_text(review_text)::FLOAT[1024] AS review_text_embedding
            FROM gold_product_reviews;
    """)
    end = perf_counter_ns()
    logger.info(
        f"Ingested rag table: gold_product_reviews_rag, {(end - start) / 1e9:.3f}s."
    )
