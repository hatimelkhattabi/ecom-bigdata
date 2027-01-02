from pyspark.sql import functions as F


# Indicateurs globaux avec Spark SQL
def global_kpis(df):

    df.createOrReplaceTempView("sales")

    return df.sparkSession.sql("""
        SELECT
            ROUND(SUM(TotalAmount), 2) AS revenue,
            COUNT(DISTINCT Invoice) AS orders,
            COUNT(DISTINCT `Customer ID`) AS customers,
            COUNT(DISTINCT StockCode) AS products,
            ROUND(
                SUM(TotalAmount) / COUNT(DISTINCT Invoice), 2
            ) AS average_basket
        FROM sales
    """)


# Ventes par pays
def sales_by_country(df):

    return df.groupBy("Country").agg(
        F.round(F.sum("TotalAmount"), 2).alias("revenue"),
        F.countDistinct("Invoice").alias("orders")
    ).orderBy(F.desc("revenue"))


# Ventes mensuelles
def monthly_sales(df):

    return df.groupBy("Year", "Month").agg(
        F.round(F.sum("TotalAmount"), 2).alias("revenue")
    ).orderBy("Year", "Month")


# Produits les plus vendus
def top_products(df):

    return df.groupBy("StockCode").agg(
        F.sum("Quantity").alias("total_quantity"),
        F.round(F.sum("TotalAmount"), 2).alias("revenue")
    ).orderBy(F.desc("total_quantity"))