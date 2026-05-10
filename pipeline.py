from time import perf_counter_ns

import duckdb

from sephora_duck_rag import etl
from sephora_duck_rag.utils.logs import get_logger
from sephora_duck_rag.utils.settings import get_settings

settings = get_settings()
logger = get_logger()


def main():
    logger.info("Pipeline start.")
    start = perf_counter_ns()
    etl.download_dataset(settings.dataset_name, settings.dataset_path)

    with duckdb.connect(settings.db_path) as con:
        etl.ingest_db_bronze(con, settings.dataset_path)
        etl.ingest_db_silver(con)
        etl.ingest_db_gold(con)
        etl.create_fts_index(con)
        etl.create_embeddings(con)
    end = perf_counter_ns()
    logger.info(f"Pipeline end, {(end - start) / 1e9:.3f}s.")


if __name__ == "__main__":
    main()
