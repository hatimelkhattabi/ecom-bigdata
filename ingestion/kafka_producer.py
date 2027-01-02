import os
import io
import boto3
import json
import time
from kafka import KafkaProducer
from collections import Counter 
from dotenv import load_dotenv
from openpyxl import load_workbook
from datetime import datetime, timezone
# Charger les variables d'environnement
load_dotenv()

# Configuration MinIO
endpoint = os.environ["MINIO_ENDPOINT"]
access_key = os.environ["MINIO_ROOT_USER"]
secret_key = os.environ["MINIO_ROOT_PASSWORD"]
bucket = os.environ["MINIO_BUCKET"]

# Connexion à MinIO
s3 = boto3.client(
    "s3",
    endpoint_url=endpoint,
    aws_access_key_id=access_key,
    aws_secret_access_key=secret_key,
    region_name="us-east-1"
)

# Chemin du dataset dans MinIO
object_key = "raw/transactions/online_retail_II.xlsx"

# Récupération du fichier Excel
print("Lecture du dataset depuis MinIO...")

response = s3.get_object(
    Bucket=bucket,
    Key=object_key
)

excel_data = response["Body"].read()
response["Body"].close()

print("Fichier récupéré avec succès.")

# Ouverture du fichier Excel
workbook = load_workbook(
    io.BytesIO(excel_data),
    read_only=True,
    data_only=True
)

# Affichage des feuilles disponibles
print("Feuilles disponibles :", workbook.sheetnames)

# Conversion en texte avec conservation des valeurs nulles
def to_string(value):
    return str(value) if value is not None else None

# Configuration Kafka
KAFKA_SERVER = os.getenv(
    "KAFKA_BOOTSTRAP_SERVERS",
    "127.0.0.1:29092"
)

TOPIC = "ecommerce_orders"

# Création du Producer Kafka
producer = KafkaProducer(
    bootstrap_servers=KAFKA_SERVER,

    value_serializer=lambda value: json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False
    ).encode("utf-8"),

    key_serializer=lambda key: key.encode("utf-8"),

    acks="all"
)

print("Producer Kafka initialisé.")

# Lecture des deux feuilles
for sheet in workbook.worksheets:

    print(f"\nFeuille : {sheet.title}")

    # Test sur 5 transactions par feuille
    for row_number, row in enumerate(
        sheet.iter_rows(
            min_row=2,
            max_row=6,
            values_only=True
        ),
        start=2
    ):

        event = {
            "event_id": f"{sheet.title}_{row_number}",
            "invoice": to_string(row[0]),
            "stock_code": to_string(row[1]),
            "description": to_string(row[2]),
            "quantity": row[3],
            "invoice_date": row[4].isoformat(),
            "price": row[5],
            "customer_id": to_string(row[6]),
            "country": row[7],
            "event_timestamp": datetime.now(
                timezone.utc
            ).isoformat()
        }

        # Envoi vers Kafka
        future = producer.send(
            TOPIC,
            key=event["invoice"],
            value=event
        )

        # Confirmation de réception par Kafka
        metadata = future.get(timeout=30)

        print(
            f"Événement envoyé | "
            f"ID : {event['event_id']} | "
            f"Topic : {metadata.topic} | "
            f"Partition : {metadata.partition} | "
            f"Offset : {metadata.offset}"
        )

        # Simulation du temps réel
        time.sleep(1)

# Fermeture des ressources
producer.flush()
producer.close()
workbook.close()

print("Envoi des événements terminé.")
