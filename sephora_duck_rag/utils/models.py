from enum import StrEnum


class TableNames(StrEnum):
    BRONZE_PRODUCTS = "bronze_products"
    BRONZE_REVIEWS = "bronze_reviews"
    SILVER_PRODUCTS = "silver_products"
    SILVER_REVIEWS = "silver_reviews"
    GOLD_PRODUCT_REVIEWS = "gold_product_reviews"
    GOLD_PRODUCT_REVIEWS_EMBEDDINGS = "gold_product_reviews_embeddings"


class TableFunctionNames(StrEnum):
    EMBED_TEXT = "embed_text"
