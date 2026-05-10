import duckdb

from sephora_duck_rag.ingestion import (
    ingest_db_bronze,
    ingest_db_gold,
    ingest_db_silver,
    ingest_files,
)
from sephora_duck_rag.text_processing import embeddings, full_text_search
from sephora_duck_rag.utils.logs import get_logger
from sephora_duck_rag.utils.settings import get_settings

settings = get_settings()
logger = get_logger()


def main():
    logger.info("Pipeline start.")
    ingest_files.download_dataset(settings.dataset_name, settings.dataset_path)

    with duckdb.connect(settings.db_path) as con:
        ingest_db_bronze.ingest_db_bronze(con, settings.dataset_path)
        ingest_db_silver.ingest_db_silver(con)
        ingest_db_gold.ingest_db_gold(con)
        full_text_search.create_fts_index(con)
        embeddings.create_embeddings(con)


if __name__ == "__main__":
    main()
