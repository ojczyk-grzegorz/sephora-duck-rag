from pathlib import Path
from time import perf_counter_ns

import duckdb

from sephora_duck_rag.etl import etl
from sephora_duck_rag.utils.logs import get_logger, processing_timer
from sephora_duck_rag.utils.settings import get_settings

settings = get_settings()
logger = get_logger()


@processing_timer("pipeline")
def run_full_pipeline():
    logger.info("Pipeline start.")
    start = perf_counter_ns()
    etl.download_dataset(settings.dataset_name, settings.dataset_path)

    with duckdb.connect(settings.db_path) as con:
        etl.ingest_db_bronze_products(
            con, Path(settings.dataset_path) / "product_info.csv"
        )
        etl.ingest_db_bronze_reviews(con, Path(settings.dataset_path) / "review*.csv")
        etl.ingest_db_silver_products(con)
        etl.ingest_db_silver_reviews(con)
        etl.ingest_db_gold(con)
        etl.create_fts_index(con)
        etl.set_embedding_function(con)
        etl.create_embeddings(con)
    end = perf_counter_ns()
    logger.info(f"Pipeline end, {(end - start) / 1e9:.3f}s.")


if __name__ == "__main__":
    run_full_pipeline()
