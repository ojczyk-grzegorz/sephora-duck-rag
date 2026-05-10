import logging
from functools import lru_cache

from sephora_duck_rag.utils.settings import get_settings

settings = get_settings()


@lru_cache
def get_logger() -> logging.Logger:
    logger = logging.getLogger(settings.logger_name)
    logger.setLevel(settings.logger_level)

    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        fmt=settings.logger_formatter_fmt, datefmt=settings.logger_formatter_datefmt
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    return logger
