import os
import io
import zipfile
import requests
import boto3

from datetime import datetime, timezone
from dotenv import load_dotenv
from botocore.exceptions import ClientError

# Charger les variables d'environnement
load_dotenv()

# Configuration MinIO
endpoint = os.environ["MINIO_ENDPOINT"]
access_key = os.environ["MINIO_ROOT_USER"]
secret_key = os.environ["MINIO_ROOT_PASSWORD"]
bucket = os.environ["MINIO_BUCKET"]

# Configuration du dataset
URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"

file_name = "online_retail_II.xlsx"
object_key = f"raw/transactions/{file_name}"

# Connexion à MinIO
s3 = boto3.client(
    "s3",
    endpoint_url=endpoint,
    aws_access_key_id=access_key,
    aws_secret_access_key=secret_key,
    region_name="us-east-1"
)

print("Client MinIO configuré.")

# Vérification des doublons
try:
    s3.head_object(Bucket=bucket, Key=object_key)

    print("Dataset déjà présent dans MinIO.")
    print("Ingestion ignorée pour éviter les doublons.")
    raise SystemExit(0)

except ClientError as error:
    if error.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
        raise

# Téléchargement du dataset
print("Téléchargement du dataset en cours...")

response = requests.get(URL, timeout=120)
response.raise_for_status()

print("Téléchargement réussi.")

# Extraction du fichier Excel
with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
    excel_data = archive.read(file_name)

print("Extraction du fichier Excel réussie.")

# Date d'ingestion
ingestion_date = datetime.now(timezone.utc).isoformat()

# Stockage dans MinIO
s3.put_object(
    Bucket=bucket,
    Key=object_key,
    Body=excel_data,
    ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    Metadata={
        "source": "UCI Online Retail II",
        "source-url": URL,
        "ingestion-date": ingestion_date
    }
)

# Vérification du stockage
result = s3.head_object(Bucket=bucket, Key=object_key)

if result["ContentLength"] != len(excel_data):
    raise RuntimeError("Taille du fichier incorrecte.")

print("Ingestion Batch réussie.")
print(f"Bucket : {bucket}")
print(f"Destination : {object_key}")
print(f"Taille : {len(excel_data) / (1024**2):.2f} Mo")
print(f"Date ingestion : {ingestion_date}")