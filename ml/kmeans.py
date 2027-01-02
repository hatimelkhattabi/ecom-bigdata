from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.sql import functions as F


def train_kmeans(df, k=4):

    # Stabiliser l'ordre des données
    df = df.repartition(1).sortWithinPartitions("customer_id")

    # Regrouper les variables RFM
    assembler = VectorAssembler(
        inputCols=["recency", "frequency", "monetary"],
        outputCol="features"
    )

    data = assembler.transform(df)

    # Standardiser les variables
    scaler = StandardScaler(
        inputCol="features",
        outputCol="scaled_features",
        withStd=True,
        withMean=True
    )

    scaler_model = scaler.fit(data)
    data = scaler_model.transform(data)

    # Entraîner le modèle
    kmeans = KMeans(
        k=k,
        seed=42,
        featuresCol="scaled_features",
        predictionCol="cluster"
    )

    model = kmeans.fit(data)
    predictions = model.transform(data)

    return model, scaler_model, predictions


def cluster_summary(df):

    return df.groupBy("cluster").agg(
        F.count("*").alias("clients"),
        F.round(F.avg("recency"), 2).alias("avg_recency"),
        F.round(F.avg("frequency"), 2).alias("avg_frequency"),
        F.round(F.avg("monetary"), 2).alias("avg_monetary")
    ).orderBy("cluster")