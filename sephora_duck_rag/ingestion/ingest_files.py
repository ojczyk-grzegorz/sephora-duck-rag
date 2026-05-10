import logging
import os

import kagglehub

from sephora_duck_rag.utils.settings import get_settings

settings = get_settings()
logger = logging.getLogger(settings.logger_name)


def download_dataset(dataset_name: str, dataset_path: str) -> None:
    logger.info("Downloading dataset.")
    os.makedirs(dataset_path, exist_ok=True)
    if not os.listdir(dataset_path):
        kagglehub.dataset_download(dataset_name, output_dir=dataset_path)
    logger.info("Dataset downloaded.")
