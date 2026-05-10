import logging
import os
from time import perf_counter_ns

import kagglehub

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
