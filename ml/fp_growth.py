# -*- coding: utf-8 -*-
"""
Règles d'association entre produits — FP-Growth (PySpark / MLlib)
=================================================================

Partie 3 du projet Big Data (Nohaila Lahyani) : identifie les produits
souvent achetés ensemble à partir des factures (paniers) du jeu de données
Online Retail II.

Utilisation
-----------
    spark-submit ml/fp_growth.py
    spark-submit ml/fp_growth.py --min-support 0.02 --min-confiance 0.3
    spark-submit ml/fp_growth.py --limite 20 --sortie resultats

Méthode
-------
1. Chaque facture devient un panier : la liste des codes produit qu'elle
   contient (collect_set), en ne gardant que les factures de plus d'un
   article (une facture à un seul article ne peut produire aucune règle).
2. FP-Growth extrait les itemsets fréquents puis les règles d'association.
3. Les codes produit sont remplacés par les libellés pour l'affichage.

Sorties (dossier --sortie, par défaut resultats/) :
    regles_association/  toutes les règles (antécédent, conséquent,
                         support, confiance, lift) avec les libellés
"""

from __future__ import annotations

import argparse
import os
import sys

from pyspark.ml.fpm import FPGrowth
from pyspark.sql import DataFrame
import pyspark.sql.functions as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kmeans import (  # noqa: E402
    CHEMIN_DEFAUT, SORTIE_DEFAUT, charger_transactions, creer_session, ecrire,
    nettoyer,
)

MIN_SUPPORT_DEFAUT = 0.02
MIN_CONFIANCE_DEFAUT = 0.30
LIMITE_DEFAUT = 15


def construire_paniers(propre: DataFrame) -> DataFrame:
    """Transforme les factures en paniers de plus d'un article."""
    paniers = (propre.groupBy("Facture")
                     .agg(F.collect_set("Produit").alias("items")))
    return paniers.filter(F.size("items") > 1)


def libelles_produits(propre: DataFrame) -> dict:
    """Dictionnaire code produit -> libellé le plus fréquent."""
    descriptions = (propre.filter(F.col("Description").isNotNull())
                          .groupBy("Produit")
                          .agg(F.first("Description", ignorenulls=True)
                                .alias("Description"))
                          .toPandas())
    return dict(zip(descriptions["Produit"], descriptions["Description"]))


def nommer(items, libelles: dict) -> str:
    """Traduit une liste de codes produit en libellés lisibles."""
    return ", ".join(str(libelles.get(code, code)) for code in items)


def afficher_regles(regles, libelles: dict, limite: int) -> None:
    """Imprime les règles de confiance la plus élevée."""
    print()
    print(f"{'Antécédent':<46}{'Conséquent':<46}"
          f"{'Conf.':>7}{'Lift':>8}{'Supp.':>7}")
    print("-" * 114)
    for regle in regles[:limite]:
        antecedent = nommer(regle["antecedent"], libelles)[:44]
        consequent = nommer(regle["consequent"], libelles)[:44]
        print(f"{antecedent:<46}{consequent:<46}"
              f"{regle['confidence']:>7.2f}{regle['lift']:>8.1f}"
              f"{regle['support']:>7.3f}")
    print()


def main(argv=None) -> int:
    parseur = argparse.ArgumentParser(
        description="Règles d'association entre produits (FP-Growth).")
    parseur.add_argument("--donnees", default=CHEMIN_DEFAUT,
                         help="CSV ou Parquet des transactions")
    parseur.add_argument("--sortie", default=SORTIE_DEFAUT,
                         help="Dossier des résultats")
    parseur.add_argument("--min-support", type=float,
                         default=MIN_SUPPORT_DEFAUT,
                         help="Support minimum (défaut : 0.02)")
    parseur.add_argument("--min-confiance", type=float,
                         default=MIN_CONFIANCE_DEFAUT,
                         help="Confiance minimum (défaut : 0.3)")
    parseur.add_argument("--limite", type=int, default=LIMITE_DEFAUT,
                         help="Nombre de règles affichées")
    arguments = parseur.parse_args(argv)

    if not os.path.exists(arguments.donnees):
        print(f"Fichier introuvable : {arguments.donnees}", file=sys.stderr)
        return 1

    spark = creer_session("Projet BigData - Regles d'association")
    spark.sparkContext.setLogLevel("ERROR")

    propre = nettoyer(charger_transactions(spark, arguments.donnees)).cache()
    paniers = construire_paniers(propre).cache()
    nb_paniers = paniers.count()
    print(f"Paniers analysés (factures de plus d'un article) : {nb_paniers}")
    print(f"Support minimum : {arguments.min_support} "
          f"(environ {int(arguments.min_support * nb_paniers)} paniers)")
    print(f"Confiance minimum : {arguments.min_confiance}")

    modele = FPGrowth(itemsCol="items",
                      minSupport=arguments.min_support,
                      minConfidence=arguments.min_confiance).fit(paniers)

    nb_itemsets = modele.freqItemsets.count()
    regles = modele.associationRules.cache()
    nb_regles = regles.count()
    print(f"Itemsets fréquents : {nb_itemsets}")
    print(f"Règles d'association : {nb_regles}")

    libelles = libelles_produits(propre)
    meilleures = (regles.orderBy(F.desc("confidence"), F.desc("lift"))
                        .limit(arguments.limite)
                        .collect())
    print(f"\n{arguments.limite} règles de confiance la plus élevée")
    afficher_regles(meilleures, libelles, arguments.limite)

    # Version lisible de toutes les règles, pour le tableau de bord.
    nommer_udf = F.udf(lambda items: nommer(items, libelles),
                       "string")
    lisibles = (regles
                .withColumn("Antecedent", nommer_udf(F.col("antecedent")))
                .withColumn("Consequent", nommer_udf(F.col("consequent")))
                .select(F.round("support", 4).alias("support"),
                        F.round("confidence", 4).alias("confiance"),
                        F.round("lift", 2).alias("lift"),
                        "Antecedent", "Consequent")
                .orderBy(F.desc("confiance"), F.desc("lift")))

    os.makedirs(arguments.sortie, exist_ok=True)
    ecrire(lisibles, arguments.sortie, "regles_association")

    spark.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
