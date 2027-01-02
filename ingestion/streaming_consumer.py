import os

from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col, to_timestamp

from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    IntegerType,
    DecimalType
)

# Configuration Kafka
KAFKA_SERVER = os.getenv(
    "KAFKA_BOOTSTRAP_SERVERS",
    "kafka:9092"
)

TOPIC = "ecommerce_orders"

# Configuration MinIO
MINIO_ENDPOINT = os.environ["MINIO_ENDPOINT"]
MINIO_USER = os.environ["MINIO_ROOT_USER"]
MINIO_PASSWORD = os.environ["MINIO_ROOT_PASSWORD"]
BUCKET = os.environ["MINIO_BUCKET"]

# Création de la session Spark
spark = (
    SparkSession.builder
    .appName("EcommerceStreamingConsumer")
    .master("local[2]")
    .config("spark.sql.shuffle.partitions", "3")
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.hadoop.fs.s3a.endpoint", MINIO_ENDPOINT)
    .config("spark.hadoop.fs.s3a.access.key", MINIO_USER)
    .config("spark.hadoop.fs.s3a.secret.key", MINIO_PASSWORD)
    .config("spark.hadoop.fs.s3a.path.style.access", "true")
    .config("spark.hadoop.fs.s3a.connection.ssl.enabled", "false")
    .config(
        "spark.hadoop.fs.s3a.impl",
        "org.apache.hadoop.fs.s3a.S3AFileSystem"
    )
    .getOrCreate()
)

# Réduction des logs
spark.sparkContext.setLogLevel("WARN")

print("Session Spark créée avec succès.")

# Déclaration du schéma des événements
schema = StructType([
    StructField("event_id", StringType(), True),
    StructField("invoice", StringType(), True),
    StructField("stock_code", StringType(), True),
    StructField("description", StringType(), True),
    StructField("quantity", IntegerType(), True),
    StructField("invoice_date", StringType(), True),
    StructField("price", DecimalType(18, 6), True),
    StructField("customer_id", StringType(), True),
    StructField("country", StringType(), True),
    StructField("event_timestamp", StringType(), True)
])
# Lecture du flux Kafka
kafka_df = (
    spark.readStream
    .format("kafka")
    .option("kafka.bootstrap.servers", KAFKA_SERVER)
    .option("subscribe", TOPIC)
    .option("startingOffsets", "earliest")
    .load()
)

print("Flux Kafka configuré.")

# Conversion JSON en DataFrame structuré
transactions_df = kafka_df.select(
    from_json(
        col("value").cast("string"),
        schema
    ).alias("data"),
    col("partition"),
    col("offset")
).select(
    "data.*",
    "partition",
    "offset"
)

# Conversion des dates
transactions_df = transactions_df.withColumn(
    "invoice_date",
    to_timestamp(col("invoice_date"))
)

transactions_df = transactions_df.withColumn(
    "event_timestamp",
    to_timestamp(col("event_timestamp"))
)
# Suppression des événements dupliqués
transactions_df = transactions_df.dropDuplicates(
    ["event_id"]
)
# Affichage du schéma
transactions_df.printSchema()

# Chemins de stockage MinIO
output_path = (
    f"s3a://{BUCKET}/raw/streaming/orders_v2/"
)

checkpoint_path = (
    f"s3a://{BUCKET}/checkpoints/orders_v2/"
)

# Écriture des événements en Parquet
query = (
    transactions_df.writeStream
    .format("parquet")
    .outputMode("append")
    .option("path", output_path)
    .option("checkpointLocation", checkpoint_path)
    .trigger(availableNow=True)
    .start()
)

print("Écriture Parquet en cours...")

query.awaitTermination()

print("Écriture Parquet terminée avec succès.")

# Vérification des données enregistrées
df_verification = spark.read.parquet(output_path)

print("Nombre de lignes enregistrées :",
      df_verification.count())

df_verification.show(10, truncate=False)

spark.stop()