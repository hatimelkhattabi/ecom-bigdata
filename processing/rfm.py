from pyspark.sql import functions as F
from datetime import timedelta


def calculate_rfm(df):

    # Date de référence
    reference_date = df.select(
        F.max("InvoiceDate")
    ).first()[0] + timedelta(days=1)

    # Conserver les clients identifiés
    df = df.filter(F.col("Customer ID").isNotNull())

    # Calcul RFM
    rfm = df.groupBy("Customer ID").agg(

        F.datediff(
            F.lit(reference_date),
            F.max("InvoiceDate")
        ).alias("recency"),

        F.countDistinct("Invoice").alias("frequency"),

        F.round(
            F.sum("TotalAmount"), 2
        ).alias("monetary")
    )

    return rfm.withColumnRenamed(
        "Customer ID", "customer_id"
    )


# Préparation des paniers pour FP-Growth
def prepare_baskets(df):

    return df.groupBy("Invoice").agg(
        F.collect_set("StockCode").alias("items")
    )