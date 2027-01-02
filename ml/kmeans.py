# -*- coding: utf-8 -*-
"""
Segmentation RFM des clients — PySpark / MLlib
==============================================

Partie 3 du projet Big Data (Nohaila Lahyani) : prépare les variables RFM,
normalise, entraîne un KMeans et écrit le profil des segments.

Ce module est aussi la brique réutilisée par `evaluation.py` (choix de k).

Utilisation
-----------
    spark-submit ml/kmeans.py
    spark-submit ml/kmeans.py --donnees data/online_retail_cleaned.csv --k 5
    spark-submit ml/kmeans.py --donnees data/transactions.parquet --sortie resultats

Le fichier d'entrée est le CSV (ou Parquet) des transactions nettoyées issu
de la partie nettoyage du groupe ; il contient les colonnes Invoice,
StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, Country.
Le nettoyage est réappliqué ici, ce qui permet de passer aussi le fichier
brut d'Online Retail II.

Sorties (dans le dossier --sortie, par défaut resultats/) :
    segments_clients/  un client par ligne avec ses variables RFM et son segment
    profils_segments/  une ligne par segment (effectif, moyennes, part du CA)
"""

from __future__ import annotations

import argparse
import os
import sys

from pyspark.ml.clustering import KMeans
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import DataFrame, SparkSession
import pyspark.sql.functions as F

CHEMIN_DEFAUT = os.environ.get("PROJET_DONNEES",
                              "data/online_retail_cleaned.csv")
SORTIE_DEFAUT = os.environ.get("PROJET_RESULTATS", "resultats")
K_DEFAUT = 5
GRAINE = 42
VARIABLES = ["Recence", "Frequence", "Montant"]

# Colonnes acceptées à l'entrée (nom interne -> variantes rencontrées).
COLONNES = {
    "Facture": ["invoice", "invoice no", "invoice_no", "facture"],
    "Produit": ["stockcode", "stock code", "stock_code", "code article"],
    "Description": ["description", "libelle", "libellé"],
    "Quantite": ["quantity", "quantite", "quantité"],
    "Date": ["invoicedate", "invoice date", "invoice_date", "date"],
    "Prix": ["price", "unitprice", "unit price", "prix"],
    "Client": ["customer id", "customerid", "customer_id", "customer id.",
               "client", "client id"],
    "Pays": ["country", "pays"],
    "Montant": ["montant", "amount", "total"],
}


# ---------------------------------------------------------------------------
# Session et lecture
# ---------------------------------------------------------------------------
def creer_session(nom: str = "Projet BigData - Segmentation RFM") -> SparkSession:
    """Crée la session Spark (ou récupère celle qui existe déjà)."""
    return (SparkSession.builder
            .appName(nom)
            .config("spark.sql.shuffle.partitions", "8")
            .getOrCreate())


def normaliser_colonnes(df: DataFrame) -> DataFrame:
    """Renomme les colonnes reconnues vers les noms internes du module."""
    correspondance = {}
    for colonne in df.columns:
        cle = str(colonne).strip().lower()
        for interne, variantes in COLONNES.items():
            if cle in variantes and interne not in correspondance.values():
                correspondance[colonne] = interne
                break
    for ancien, nouveau in correspondance.items():
        df = df.withColumnRenamed(ancien, nouveau)
    return df


def charger_transactions(spark: SparkSession, chemin: str) -> DataFrame:
    """Lit le CSV ou le Parquet des transactions et normalise les colonnes."""
    if chemin.endswith(".parquet") or chemin.endswith(".parquet/"):
        df = spark.read.parquet(chemin)
    else:
        df = (spark.read
              .option("header", True)
              .option("inferSchema", True)
              .option("encoding", "UTF-8")
              .csv(chemin))
    return normaliser_colonnes(df)


def nettoyer(df: DataFrame) -> DataFrame:
    """Applique les règles de nettoyage du projet (idempotent).

    Supprime les ventes sans client identifié, les quantités négatives ou
    nulles, les prix nuls ou négatifs et les factures d'annulation.
    """
    df = (df.withColumn("Facture", F.trim(F.col("Facture").cast("string")))
            .withColumn("Produit", F.trim(F.col("Produit").cast("string")))
            .withColumn("Date", F.to_timestamp("Date"))
            .withColumn("Quantite", F.col("Quantite").cast("double"))
            .withColumn("Prix", F.col("Prix").cast("double"))
            .withColumn("Client", F.col("Client").cast("double")))

    df = df.dropna(subset=["Client", "Date", "Quantite", "Prix"])
    df = df.filter(~F.upper(F.col("Facture")).startswith("C"))
    df = df.filter((F.col("Quantite") > 0) & (F.col("Prix") > 0))
    df = df.withColumn("Client", F.col("Client").cast("long"))
    if "Montant" not in df.columns:
        df = df.withColumn("Montant", F.col("Quantite") * F.col("Prix"))
    if "Description" not in df.columns:
        df = df.withColumn("Description", F.col("Produit"))
    if "Pays" not in df.columns:
        df = df.withColumn("Pays", F.lit("Non renseigné"))
    return df


# ---------------------------------------------------------------------------
# Variables RFM, normalisation, modèle
# ---------------------------------------------------------------------------
def calculer_rfm(df: DataFrame) -> DataFrame:
    """Une ligne par client : récence, fréquence, montant."""
    date_reference = df.agg(F.max("Date")).first()[0]
    return (df.groupBy("Client")
              .agg(F.datediff(F.lit(date_reference), F.max("Date"))
                     .alias("Recence"),
                   F.countDistinct("Facture").alias("Frequence"),
                   F.sum("Montant").alias("Montant")))


def normaliser(rfm: DataFrame):
    """Centre et réduit les trois variables (StandardScaler).

    Indispensable avant KMeans : le montant se compte en milliers d'euros,
    la récence en jours et la fréquence en unités. Sans normalisation, la
    distance euclidienne ne dépendrait plus que du montant.
    """
    assembleur = VectorAssembler(inputCols=VARIABLES,
                                 outputCol="features_brutes")
    scaler = StandardScaler(inputCol="features_brutes", outputCol="features",
                            withMean=True, withStd=True)
    vecteurs = assembleur.transform(rfm)
    modele_scaler = scaler.fit(vecteurs)
    return modele_scaler.transform(vecteurs), modele_scaler


def entrainer(rfm_normalise: DataFrame, k: int = K_DEFAUT,
              graine: int = GRAINE) -> DataFrame:
    """Entraîne KMeans et renvoie les clients avec leur numéro de cluster."""
    modele = KMeans(featuresCol="features", k=k, seed=graine).fit(rfm_normalise)
    # MLlib nomme la colonne de sortie "prediction" : on la renomme.
    return modele.transform(rfm_normalise).withColumnRenamed("prediction",
                                                             "cluster")


def profils_clusters(clients: DataFrame) -> list:
    """Profil moyen de chaque cluster, trié par montant décroissant."""
    profils = (clients.groupBy("cluster")
                      .agg(F.count("*").alias("Nb_clients"),
                           F.round(F.avg("Recence"), 1).alias("R_moyen"),
                           F.round(F.avg("Frequence"), 1).alias("F_moyen"),
                           F.round(F.avg("Montant"), 1).alias("M_moyen"),
                           F.sum("Montant").alias("CA"))
                      .orderBy(F.desc("M_moyen"))
                      .collect())
    total = sum(ligne["CA"] for ligne in profils) or 1.0
    return [{"cluster": ligne["cluster"],
             "nb_clients": ligne["Nb_clients"],
             "r_moyen": ligne["R_moyen"],
             "f_moyen": ligne["F_moyen"],
             "m_moyen": ligne["M_moyen"],
             "part_ca": 100.0 * ligne["CA"] / total} for ligne in profils]


def nommer_segments(profils: list) -> dict:
    """Donne un nom métier à chaque cluster à partir de son profil RFM.

    Les numéros de cluster dépendent de l'initialisation : on les nomme donc
    par leurs caractéristiques, comme dans le compte rendu (section 7).
    """
    noms = {}
    recences = sorted(p["r_moyen"] for p in profils)
    frequences = sorted(p["f_moyen"] for p in profils)
    montants = sorted(p["m_moyen"] for p in profils)
    mediane_r = recences[len(recences) // 2]
    mediane_f = frequences[len(frequences) // 2]
    mediane_m = montants[len(montants) // 2]

    # 1. Clients perdus : récence maximale avec une fréquence faible.
    candidats = [p for p in profils if p["f_moyen"] < mediane_f]
    if candidats:
        perdus = max(candidats, key=lambda p: p["r_moyen"])
        noms[perdus["cluster"]] = "Clients perdus (churn)"

    # 2. Très gros comptes : les deux montants moyens les plus élevés.
    restants = sorted([p for p in profils if p["cluster"] not in noms],
                      key=lambda p: -p["m_moyen"])
    etiquettes = ["Clients exceptionnels (gros revendeurs)",
                  "Très grands comptes"]
    for rang, profil in enumerate(restants[:2]):
        if profil["m_moyen"] > 3 * mediane_m:
            noms[profil["cluster"]] = etiquettes[rang]

    # 3. VIP : meilleure fréquence parmi les clients récents.
    recents = [p for p in profils
               if p["cluster"] not in noms and p["r_moyen"] <= mediane_r]
    if recents:
        vip = max(recents, key=lambda p: p["f_moyen"])
        noms[vip["cluster"]] = "Clients VIP fidèles"

    # 4. Le reste : clients réguliers.
    for profil in profils:
        noms.setdefault(profil["cluster"], "Clients réguliers")
    return noms


# ---------------------------------------------------------------------------
# Affichage
# ---------------------------------------------------------------------------
def afficher_profils(profils: list, noms: dict) -> None:
    """Imprime le tableau des segments dans la console."""
    print()
    print(f"{'Cluster':<8}{'Segment':<44}{'Clients':>9}"
          f"{'R moy.':>9}{'F moy.':>9}{'M moy.':>12}{'% CA':>8}")
    print("-" * 99)
    for profil in sorted(profils, key=lambda p: p["cluster"]):
        print(f"{profil['cluster']:<8}{noms[profil['cluster']]:<44}"
              f"{profil['nb_clients']:>9}{profil['r_moyen']:>9.1f}"
              f"{profil['f_moyen']:>9.1f}{profil['m_moyen']:>12.1f}"
              f"{profil['part_ca']:>8.1f}")
    print()


def ecrire(df: DataFrame, dossier: str, nom: str) -> None:
    """Écrit un DataFrame en CSV (un seul fichier part-*.csv)."""
    chemin = os.path.join(dossier, nom)
    (df.coalesce(1)
       .write.mode("overwrite")
       .option("header", True)
       .csv(chemin))
    print(f"  -> {chemin}/")


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parseur = argparse.ArgumentParser(
        description="Segmentation RFM des clients (KMeans, PySpark MLlib).")
    parseur.add_argument("--donnees", default=CHEMIN_DEFAUT,
                         help="CSV ou Parquet des transactions")
    parseur.add_argument("--sortie", default=SORTIE_DEFAUT,
                         help="Dossier des résultats")
    parseur.add_argument("--k", type=int, default=K_DEFAUT,
                         help="Nombre de clusters (défaut : 5)")
    parseur.add_argument("--graine", type=int, default=GRAINE,
                         help="Graine de KMeans (défaut : 42)")
    arguments = parseur.parse_args(argv)

    if not os.path.exists(arguments.donnees):
        print(f"Fichier introuvable : {arguments.donnees}", file=sys.stderr)
        return 1

    spark = creer_session()
    spark.sparkContext.setLogLevel("ERROR")

    print(f"Lecture de {arguments.donnees}")
    brut = charger_transactions(spark, arguments.donnees)
    propre = nettoyer(brut).cache()

    nb_lignes = propre.count()
    nb_clients = propre.select("Client").distinct().count()
    date_reference = propre.agg(F.max("Date")).first()[0]
    print(f"Lignes après nettoyage : {nb_lignes}")
    print(f"Clients identifiés : {nb_clients}")
    print(f"Date de référence : {date_reference}")

    rfm = calculer_rfm(propre).cache()
    rfm_normalise, _ = normaliser(rfm)
    clients = entrainer(rfm_normalise, arguments.k, arguments.graine).cache()

    profils = profils_clusters(clients)
    noms = nommer_segments(profils)
    print(f"\nKMeans k={arguments.k}, graine={arguments.graine}")
    afficher_profils(profils, noms)

    # Réponse à la question du projet : part de clients perdus.
    perdus = [p for p in profils
              if noms[p["cluster"]] == "Clients perdus (churn)"]
    if perdus:
        part = 100.0 * perdus[0]["nb_clients"] / nb_clients
        print(f"Clients perdus : {perdus[0]['nb_clients']} sur {nb_clients} "
              f"({part:.1f} %)")

    os.makedirs(arguments.sortie, exist_ok=True)
    etiquettes = F.create_map(*[element for cluster, nom in noms.items()
                                for element in (F.lit(cluster), F.lit(nom))])
    ecrire(clients.select("Client", "Recence", "Frequence", "Montant",
                          "cluster",
                          etiquettes[F.col("cluster")].alias("Segment")),
           arguments.sortie, "segments_clients")

    profils_df = spark.createDataFrame(
        [(p["cluster"], noms[p["cluster"]], p["nb_clients"], p["r_moyen"],
          p["f_moyen"], p["m_moyen"], round(p["part_ca"], 1)) for p in profils],
        "cluster int, segment string, nb_clients long, r_moyen double, "
        "f_moyen double, m_moyen double, part_ca double")
    ecrire(profils_df.orderBy("cluster"), arguments.sortie, "profils_segments")

    spark.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
