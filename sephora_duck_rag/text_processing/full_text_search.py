from time import perf_counter_ns

import duckdb

from sephora_duck_rag.utils.logs import get_logger

logger = get_logger()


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
