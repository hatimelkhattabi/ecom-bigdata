"""Depuis ecom-bigdata : python processing/run_processing.py [--build]
Sans option, vérifie les sorties du notebook sans les modifier.
--build reconstruit dans runs/<date>/data et runs/<date>/models.
"""
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
CLEAN = "transactions sales customers".split()
GOLD = ("kpi_sales sales_by_country monthly_sales top_products customer_rfm "
        "product_baskets customer_segments cluster_summary association_rules "
        "sales_by_continent enriched_transactions").split()
RFM = ["recency", "frequency", "monetary"]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(spark, root):
    from pyspark.ml.clustering import KMeansModel
    from pyspark.ml.feature import StandardScalerModel, VectorAssembler
    from pyspark.ml.fpm import FPGrowthModel
    from pyspark.sql import functions as F

    def read(name):
        return spark.read.parquet(str(root / "data" / "gold" / name))

    counts = {}
    for zone, names in [("clean", CLEAN), ("gold", GOLD)]:
        for name in names:
            path = root / "data" / zone / name
            check(path.is_dir(), f"Dossier absent : {path}")
            counts[name] = spark.read.parquet(str(path)).count()
            print(f"{zone}/{name} : {counts[name]}", flush=True)
            check(counts[name] > 0, f"Table vide : {name}")
    check(counts["transactions"] >= counts["sales"] >= counts["customers"],
          "Effectifs Clean incohérents")
    check(counts["sales"] == counts["enriched_transactions"],
          "La jointure a modifié le nombre de ventes")
    check(counts["customer_rfm"] == counts["customer_segments"],
          "Nombre de clients incohérent")
    models = root / "models"
    km = KMeansModel.load(str(models / "kmeans"))
    scaler = StandardScalerModel.load(str(models / "scaler"))
    fp = FPGrowthModel.load(str(models / "fp_growth"))
    print("Trois modèles rechargés.", flush=True)
    rfm = read("customer_rfm")
    features = VectorAssembler(inputCols=RFM, outputCol="features").transform(rfm)
    predicted = km.transform(scaler.transform(features)).select("customer_id", "cluster")
    saved = read("customer_segments").select("customer_id", "cluster")
    check(predicted.exceptAll(saved).limit(1).count() == 0,
          "Les segments enregistrés diffèrent des prédictions du modèle")
    check(counts["cluster_summary"] == km.getK(), "Nombre de clusters incohérent")
    check(fp.associationRules.count() == counts["association_rules"],
          "Nombre de règles différent après rechargement")
    if "segment" not in read("customer_segments").columns:
        print("Attention : colonne segment absente, seuls les numéros sont disponibles.")
    print("Vérifications réussies.", flush=True)


def convert_excel(source, target):
    from openpyxl import load_workbook
    cols = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate",
            "Price", "Customer ID", "Country"]
    book = load_workbook(source, read_only=True, data_only=True)
    try:
        check(len(book.worksheets) == 2, "Deux feuilles attendues dans Online Retail II")
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(cols)
            for sheet in book.worksheets:
                print("Lecture de", sheet.title, flush=True)
                rows = sheet.iter_rows(values_only=True)
                header = list(next(rows))
                idx = [header.index(c) for c in cols]
                for row in rows:
                    values = [row[i] for i in idx]
                    if any(v is not None for v in values):
                        writer.writerow(values)
    finally:
        book.close()


def build(spark, out, source):
    from pyspark.sql import functions as F
    from cleaning import clean_data, filter_valid_sales, filter_identified_customers
    from transformation import transform_data, enrich_geography
    from analysis import global_kpis, sales_by_country, monthly_sales, top_products
    from rfm import calculate_rfm, prepare_baskets
    from kmeans import train_kmeans, cluster_summary
    from evaluation import evaluate_kmeans
    from fp_growth import train_fp_growth

    def save(name, df):
        zone = "clean" if name in CLEAN else "gold"
        target = str(out / "data" / zone / name)
        print("Écriture", name, flush=True)
        df.write.mode("errorifexists").parquet(target)
        return spark.read.parquet(target)

    geo = spark.read.csv(str(ROOT / "data/country-codes.csv"), header=True,
                         multiLine=True, escape='"').select(
        F.col("ISO3166-1-Alpha-2").alias("ISO"),
        F.col("CLDR display name").alias("Country"), "Continent")
    with tempfile.TemporaryDirectory() as tmp:
        if source.suffix.lower() == ".xlsx":
            target = Path(tmp) / "transactions.csv"
            convert_excel(source, target)
            source = target
        schema = ("Invoice STRING, StockCode STRING, Description STRING, Quantity LONG, "
                  "InvoiceDate TIMESTAMP, Price DOUBLE, `Customer ID` DOUBLE, Country STRING")
        raw = spark.read.csv(str(source), schema=schema, header=True, enforceSchema=False,
                             multiLine=True, escape='"', mode="FAILFAST")
        clean = save("transactions", clean_data(raw))

    sales = save("sales", filter_valid_sales(clean))
    save("customers", filter_identified_customers(sales))
    data = transform_data(sales)
    enriched = enrich_geography(data, geo).fillna({"ISO": "Unknown", "Continent": "Unknown"})
    enriched = save("enriched_transactions", enriched)
    check(sales.count() == enriched.count(), "Jointure géographique incohérente")
    save("sales_by_continent", enriched.groupBy("Continent").agg(
        F.round(F.sum("TotalAmount"), 2).alias("revenue"),
        F.countDistinct("Invoice").alias("orders")).orderBy(F.desc("revenue")))
    for name, func in [("kpi_sales", global_kpis), ("sales_by_country", sales_by_country),
                       ("monthly_sales", monthly_sales), ("top_products", top_products)]:
        save(name, func(data))
    rfm = save("customer_rfm", calculate_rfm(data))
    baskets = save("product_baskets", prepare_baskets(data))
    km, scaler, predictions = train_kmeans(rfm, k=4)
    print("Silhouette K=4 :", evaluate_kmeans(predictions), flush=True)
    summary = cluster_summary(predictions)
    # Reproduire les libellés du notebook si les profils restent comparables.
    profiles = summary.orderBy("avg_monetary").collect()
    check(len(profiles) == 4, "Quatre groupes attendus")
    check(all(a.avg_recency > b.avg_recency and a.avg_frequency < b.avg_frequency
              for a, b in zip(profiles, profiles[1:])),
          "Les profils RFM ont changé. Revoir les libellés avant publication.")
    labels = ["Inactifs", "Reguliers", "VIP", "Grands comptes"]
    mapping = spark.createDataFrame([(r.cluster, s) for r, s in zip(profiles, labels)],
                                    ["cluster", "segment"])
    save("cluster_summary", summary)
    save("customer_segments", predictions.select("customer_id", *RFM, "cluster")
         .join(F.broadcast(mapping), "cluster"))
    fp = train_fp_growth(baskets)
    save("association_rules", fp.associationRules)
    for name, model in [("kmeans", km), ("scaler", scaler), ("fp_growth", fp)]:
        model.save(str(out / "models" / name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Recalcul local dans runs/")
    parser.add_argument("--source", type=Path, default=ROOT / "data/online_retail_II.xlsx",
                        help="Classeur ou CSV avec les huit colonnes dans l'ordre initial")
    parser.add_argument("--verify-dir", type=Path, help="Dossier contenant data/ et models/")
    args = parser.parse_args()
    if args.build and args.verify_dir:
        parser.error("Choisir --build ou --verify-dir")
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.appName("EcomProcessing").master("local[2]")
             .config("spark.sql.shuffle.partitions", "8").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    try:
        out = (args.verify_dir or ROOT).resolve()
        if args.build:
            run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            out = ROOT / "runs" / run
            out.mkdir(parents=True, exist_ok=False)
            print("Nouvelle exécution :", out, flush=True)
            build(spark, out, args.source.resolve())
        verify(spark, out)
        if args.build:
            (out / "_VERIFIED").touch()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
