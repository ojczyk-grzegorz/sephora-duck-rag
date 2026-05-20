import duckdb
from utils.models import TableNames


def transform_products_bronze_to_silver(con: duckdb.DuckDBPyConnection) -> None:
    return con.execute(f"""
        SELECT
            product_id
            ,product_name
            ,brand_id
            ,brand_name
            ,price_usd
            ,primary_category
            ,secondary_category
            ,tertiary_category
            ,sephora_exclusive
            ,highlights
            ,split(ingredients, '|') AS ingredients
        FROM {TableNames.BRONZE_PRODUCTS};
    """)