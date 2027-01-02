from pyspark.sql import functions as F


def transform_data(df):

    # Calculer le montant de chaque ligne
    df = df.withColumn(
        "TotalAmount",
        F.round(F.col("Quantity") * F.col("Price"), 2)
    )

    # Extraire les informations temporelles
    df = df.withColumn("Year", F.year("InvoiceDate"))
    df = df.withColumn("Month", F.month("InvoiceDate"))
    df = df.withColumn("Day", F.dayofmonth("InvoiceDate"))
    df = df.withColumn("Hour", F.hour("InvoiceDate"))

    return df

# Enrichissement géographique
def enrich_geography(df, geo):

    geo = geo.withColumn(
        "Country",
        F.when(F.col("ISO") == "IE", "EIRE")
         .when(F.col("ISO") == "US", "USA")
         .when(F.col("ISO") == "GB", "United Kingdom")
         .when(F.col("ISO") == "ZA", "RSA")
         .when(F.col("ISO") == "CZ", "Czech Republic")
         .otherwise(F.col("Country"))
    )

    return df.join(geo, on="Country", how="left")