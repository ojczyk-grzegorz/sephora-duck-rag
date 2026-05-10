from sephora_duck_rag.ingestion import ingest_files
from sephora_duck_rag.logs import get_logger
from sephora_duck_rag.settings import get_settings

settings = get_settings()
logger = get_logger()


def main():
    logger.info("Pipeline start.")
    ingest_files.download_dataset(settings.dataset_name, settings.dataset_path)


if __name__ == "__main__":
    main()
