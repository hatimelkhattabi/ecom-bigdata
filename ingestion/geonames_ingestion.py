import os
import requests
import boto3

from datetime import datetime, timezone
from dotenv import load_dotenv
from botocore.exceptions import ClientError

# Chargement des variables d'environnement
load_dotenv()

# Configuration MinIO
endpoint = os.environ["MINIO_ENDPOINT"]
access_key = os.environ["MINIO_ROOT_USER"]
secret_key = os.environ["MINIO_ROOT_PASSWORD"]
bucket = os.environ["MINIO_BUCKET"]

# Configuration GeoNames
URL = "https://download.geonames.org/export/dump/countryInfo.txt"

object_key = "raw/geography/countryInfo.txt"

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

    print("GeoNames déjà présent dans MinIO.")
    print("Ingestion ignorée pour éviter les doublons.")
    raise SystemExit(0)

except ClientError as error:
    if error.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
        raise

# Téléchargement de GeoNames
print("Téléchargement de GeoNames en cours...")

response = requests.get(URL, timeout=120)
response.raise_for_status()

data = response.content

print("Téléchargement réussi.")

# Vérification du contenu
if b"#ISO\tISO3" not in data:
    raise ValueError("Format GeoNames invalide.")

# Date d'ingestion
ingestion_date = datetime.now(timezone.utc).isoformat()

# Stockage dans MinIO
s3.put_object(
    Bucket=bucket,
    Key=object_key,
    Body=data,
    ContentType="text/plain; charset=utf-8",
    Metadata={
        "source": "GeoNames",
        "source-url": URL,
        "ingestion-date": ingestion_date
    }
)

# Vérification du stockage
result = s3.head_object(Bucket=bucket, Key=object_key)

if result["ContentLength"] != len(data):
    raise RuntimeError("Taille du fichier incorrecte.")

print("Ingestion GeoNames réussie.")
print(f"Bucket : {bucket}")
print(f"Destination : {object_key}")
print(f"Taille : {len(data) / 1024:.2f} Ko")
print(f"Date ingestion : {ingestion_date}")