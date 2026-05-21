import logging
from collections.abc import Callable
from functools import lru_cache
from time import perf_counter_ns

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


logger = get_logger()


def processing_timer(table_name: str):
    def decorator(func: Callable):
        def wrapper(*args, **kwargs):
            logger.info(f"Processing: {table_name}.")
            start = perf_counter_ns()
            result = func(*args, **kwargs)
            end = perf_counter_ns()
            logger.info(f"Processed: {table_name}, {(end - start) / 1e9:.3f}s.")
            return result

        return wrapper

    return decorator
