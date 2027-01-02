from pyspark.sql import functions as F


def quality_tests(df):

    results = df.select(

        F.count("*").alias("total_rows"),

        F.count(F.when(
            F.col("Description").isNull(), 1
        )).alias("missing_descriptions"),

        F.count(F.when(
            F.col("Quantity") <= 0, 1
        )).alias("invalid_quantity"),

        F.count(F.when(
            F.col("Price") <= 0, 1
        )).alias("invalid_price"),

        F.count(F.when(
            F.col("Invoice").startswith("C"), 1
        )).alias("cancelled_invoices")

    )

    return results