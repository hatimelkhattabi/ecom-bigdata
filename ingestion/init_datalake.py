import os

import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv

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

# Vérification et création du bucket
try:
    s3.head_bucket(Bucket=bucket)
    print(f"Bucket existant : {bucket}")

except ClientError as error:
    if error.response["ResponseMetadata"]["HTTPStatusCode"] == 404:
        s3.create_bucket(Bucket=bucket)
        print(f"Bucket créé : {bucket}")
    else:
        raise

# Création des trois zones
zones = ["raw/", "clean/", "gold/"]

for zone in zones:
    try:
        s3.head_object(Bucket=bucket, Key=zone)
        print(f"Zone existante : {zone}")

    except ClientError as error:
        if error.response["ResponseMetadata"]["HTTPStatusCode"] == 404:
            s3.put_object(
                Bucket=bucket,
                Key=zone,
                Body=b""
            )
            print(f"Zone créée : {zone}")
        else:
            raise

print("Data Lake initialisé avec succès.")