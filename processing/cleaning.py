from pyspark.sql import functions as F


# Nettoyer les descriptions
def clean_description(df):
    return df.withColumn(
        "Description",
        F.when(
            F.col("Description").isNull() |
            (F.trim(F.col("Description")) == ""),
            "Unknown"
        ).otherwise(F.trim(F.col("Description")))
    )


# Supprimer les lignes strictement identiques
def remove_duplicates(df):
    return df.dropDuplicates()


# Conserver les ventes commerciales
def filter_valid_sales(df):
    return df.filter(
        (~F.col("Invoice").startswith("C")) &
        (F.col("Quantity") > 0) &
        (F.col("Price") > 0)
    )


# Conserver les clients identifiés pour le ML
def filter_identified_customers(df):
    return df.filter(F.col("Customer ID").isNotNull())


# Appliquer le nettoyage
def clean_data(df):
    df = remove_duplicates(df)
    df = clean_description(df)
    return df