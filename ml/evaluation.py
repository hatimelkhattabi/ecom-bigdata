# -*- coding: utf-8 -*-
"""
Évaluation du clustering — score de silhouette (PySpark / MLlib)
=================================================================

Partie 3 du projet Big Data (Nohaila Lahyani) : choisit le nombre de
clusters k de façon argumentée, en calculant le score de silhouette pour
k = 2 à 8 sur les variables RFM normalisées.

Utilisation
-----------
    spark-submit ml/evaluation.py
    spark-submit ml/evaluation.py --k-min 2 --k-max 8 --k-retenu 5

Sortie (dossier --sortie, par défaut resultats/) :
    silhouette_k/  une ligne par k avec le score obtenu

Remarque importante pour la soutenance : ClusteringEvaluator utilise par
défaut la distance euclidienne au carré (squaredEuclidean). Les scores sont
donc plus élevés que ceux d'une silhouette calculée sur des distances
euclidiennes classiques. Ce qui compte, c'est l'évolution d'un k à l'autre,
calculée dans les mêmes conditions.
"""

from __future__ import annotations

import argparse
import os
import sys

from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator

# Permet d'importer kmeans.py quel que soit le dossier de lancement.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kmeans import (  # noqa: E402
    CHEMIN_DEFAUT, GRAINE, SORTIE_DEFAUT, calculer_rfm, charger_transactions,
    creer_session, ecrire, nettoyer, normaliser,
)

K_MIN_DEFAUT = 2
K_MAX_DEFAUT = 8
K_RETENU_DEFAUT = 5


def calculer_silhouettes(rfm_normalise, k_min: int, k_max: int,
                         graine: int) -> list:
    """Renvoie la liste des (k, score) pour k allant de k_min à k_max."""
    evaluateur = ClusteringEvaluator(featuresCol="features")
    resultats = []
    for k in range(k_min, k_max + 1):
        modele = KMeans(featuresCol="features", k=k, seed=graine).fit(
            rfm_normalise)
        score = evaluateur.evaluate(modele.transform(rfm_normalise))
        resultats.append((k, float(score)))
        print(f"  k = {k} : silhouette = {score:.4f}")
    return resultats


def afficher(resultats: list, k_retenu: int) -> None:
    """Imprime le tableau des scores et la lecture associée."""
    print()
    print(f"{'k':<6}{'Silhouette':>12}   Lecture")
    print("-" * 52)
    meilleur_k = max(resultats, key=lambda couple: couple[1])[0]
    for k, score in resultats:
        if k == k_retenu:
            lecture = "retenu pour le modèle final"
        elif k == meilleur_k:
            lecture = "score maximal"
        else:
            lecture = ""
        print(f"{k:<6}{score:>12.4f}   {lecture}")
    print()
    print(f"Score maximal : k = {meilleur_k}")
    print(f"Modèle retenu : k = {k_retenu} "
          "(meilleur compromis qualité / lisibilité métier)")


def main(argv=None) -> int:
    parseur = argparse.ArgumentParser(
        description="Score de silhouette pour k = 2 à 8 (PySpark MLlib).")
    parseur.add_argument("--donnees", default=CHEMIN_DEFAUT,
                         help="CSV ou Parquet des transactions")
    parseur.add_argument("--sortie", default=SORTIE_DEFAUT,
                         help="Dossier des résultats")
    parseur.add_argument("--k-min", type=int, default=K_MIN_DEFAUT)
    parseur.add_argument("--k-max", type=int, default=K_MAX_DEFAUT)
    parseur.add_argument("--k-retenu", type=int, default=K_RETENU_DEFAUT)
    parseur.add_argument("--graine", type=int, default=GRAINE)
    arguments = parseur.parse_args(argv)

    if not os.path.exists(arguments.donnees):
        print(f"Fichier introuvable : {arguments.donnees}", file=sys.stderr)
        return 1

    spark = creer_session("Projet BigData - Evaluation du clustering")
    spark.sparkContext.setLogLevel("ERROR")

    propre = nettoyer(charger_transactions(spark, arguments.donnees)).cache()
    rfm = calculer_rfm(propre).cache()
    rfm_normalise, _ = normaliser(rfm)

    print(f"Recherche du meilleur k sur {rfm.count()} clients "
          f"(graine {arguments.graine})")
    resultats = calculer_silhouettes(rfm_normalise, arguments.k_min,
                                     arguments.k_max, arguments.graine)
    afficher(resultats, arguments.k_retenu)

    os.makedirs(arguments.sortie, exist_ok=True)
    donnees = spark.createDataFrame([(k, round(score, 4))
                                     for k, score in resultats],
                                    "k int, silhouette double")
    ecrire(donnees.orderBy("k"), arguments.sortie, "silhouette_k")

    spark.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
