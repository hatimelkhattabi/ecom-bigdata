# -*- coding: utf-8 -*-
"""
Tableau de bord — Projet Big Data (Online Retail II)
====================================================

Partie 3 du projet (Nohaila Lahyani) : application Streamlit qui présente
les résultats du Machine Learning — segments clients (KMeans sur variables
RFM) et produits achetés ensemble (règles d'association FP-Growth) — ainsi
que les ventes.

Lancement
---------
    pip install streamlit pandas scikit-learn numpy
    streamlit run dashboard/app.py

Dans l'environnement Docker du projet (port 8501 exposé) :
    streamlit run dashboard/app.py --server.address 0.0.0.0 --server.port 8501

Données
-------
L'application lit le CSV des transactions nettoyées produit par le notebook
PySpark (805 549 lignes). Le chemin se règle en haut de ce fichier
(CHEMIN_DEFAUT) ou dans la barre latérale, ou par la variable
d'environnement PROJET_DONNEES. Colonnes attendues : Invoice, StockCode,
Description, Quantity, InvoiceDate, Price, Customer ID, Country (les noms
sont reconnus sans tenir compte de la casse). Le nettoyage est réappliqué au
chargement, donc le fichier brut d'Online Retail II fonctionne aussi.

Depuis le notebook Colab :
    clean.toPandas().to_csv("online_retail_cleaned.csv", index=False)

Remarque
--------
Aucune dépendance à Spark : les segments sont recalculés avec scikit-learn
et les règles avec un FP-Growth simplifié (paires d'articles), pour que
l'application tourne dans un conteneur léger. Les segments sont les mêmes
que dans le notebook ; les effectifs peuvent varier de quelques clients
selon l'initialisation de KMeans. Les chiffres de référence restent ceux du
compte rendu (exécution Colab / PySpark 4.2.1).
"""

import os
from collections import Counter
from itertools import combinations

import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Paramètres
# ---------------------------------------------------------------------------
DOSSIER_PROJET = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHEMIN_DEFAUT = os.environ.get(
    "PROJET_DONNEES",
    os.path.join(DOSSIER_PROJET, "data", "online_retail_cleaned.csv"))
NB_CLUSTERS = 5        # k retenu par le scan de silhouette
GRAINE = 42            # random_state de KMeans
MIN_SUPPORT = 0.02     # support minimum des règles d'association
MIN_CONFIANCE = 0.30   # confiance minimum des règles
NB_REGLES = 15         # nombre de règles affichées

PAGES = [
    ("pages/ventes.py", "Ventes", "📈",
     "Chiffre d'affaires par mois, pays et produits les plus vendus."),
    ("pages/clients.py", "Clients", "👥",
     "Segmentation RFM : cinq profils de clients et leur poids économique."),
    ("pages/produits.py", "Produits", "🛒",
     "Produits achetés ensemble : règles d'association, confiance et lift."),
]

INTERPRETATIONS = {
    "Clients VIP fidèles":
        "Achat récent, très fréquent et montant élevé : le cœur de la valeur. "
        "À choyer (programme de fidélité, service dédié).",
    "Clients perdus (churn)":
        "Dernier achat très ancien et très peu de commandes : le segment à "
        "réactiver en priorité (campagne de relance).",
    "Très grands comptes":
        "Très peu de clients mais des montants très élevés : suivi commercial "
        "individualisé.",
    "Clients réguliers":
        "Comportement moyen : le socle de la base. À faire monter en fréquence "
        "grâce aux ventes croisées issues des règles d'association.",
    "Clients exceptionnels (gros revendeurs)":
        "Montants hors norme (revendeurs) : à traiter à part, ce sont des "
        "valeurs atypiques pour la moyenne.",
}

COLONNES = {
    "Invoice": ["invoice", "invoice no", "invoice_no", "facture"],
    "StockCode": ["stockcode", "stock code", "stock_code", "code article"],
    "Description": ["description", "libelle", "libellé"],
    "Quantity": ["quantity", "quantite", "quantité"],
    "InvoiceDate": ["invoicedate", "invoice date", "invoice_date", "date"],
    "Price": ["price", "unitprice", "unit price", "prix"],
    "Customer ID": ["customer id", "customerid", "customer_id", "customer id.",
                    "client", "client id", "id client"],
    "Country": ["country", "pays"],
    "Montant": ["montant", "amount", "total"],
}


# ---------------------------------------------------------------------------
# Chargement et préparation des données
# ---------------------------------------------------------------------------
def normaliser_colonnes(df: pd.DataFrame) -> pd.DataFrame:
    """Renomme les colonnes reconnues vers les noms internes."""
    correspondance = {}
    for colonne in df.columns:
        cle = str(colonne).strip().lower()
        for interne, variantes in COLONNES.items():
            if cle in variantes and interne not in correspondance.values():
                correspondance[colonne] = interne
                break
    return df.rename(columns=correspondance)


@st.cache_data(show_spinner="Chargement et nettoyage des transactions…")
def charger_transactions(chemin: str) -> pd.DataFrame:
    """Lit le CSV et réapplique le nettoyage du notebook (idempotent)."""
    df = pd.read_csv(chemin, low_memory=False)
    df = normaliser_colonnes(df)

    manquantes = [c for c in ["Invoice", "StockCode", "Quantity",
                              "InvoiceDate", "Price", "Customer ID"]
                  if c not in df.columns]
    if manquantes:
        raise ValueError(
            "Colonnes absentes du fichier : " + ", ".join(manquantes)
            + ". Colonnes trouvées : " + ", ".join(map(str, df.columns)))

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Invoice"] = df["Invoice"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    for colonne in ("Customer ID", "Quantity", "Price"):
        df[colonne] = pd.to_numeric(df[colonne], errors="coerce")

    # Règles de nettoyage identiques à celles du notebook PySpark.
    df = df.dropna(subset=["Customer ID", "InvoiceDate", "Quantity", "Price"])
    df = df[~df["Invoice"].str.upper().str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]

    df["Customer ID"] = df["Customer ID"].astype(int)
    if "Montant" not in df.columns:
        df["Montant"] = df["Quantity"] * df["Price"]
    if "Country" not in df.columns:
        df["Country"] = "Non renseigné"
    if "Description" not in df.columns:
        df["Description"] = df["StockCode"]
    return df.reset_index(drop=True)


@st.cache_data(show_spinner="Calcul des indicateurs RFM…")
def calculer_rfm(chemin: str):
    """Récence (jours), fréquence (factures), montant (£) par client."""
    df = charger_transactions(chemin)
    date_reference = df["InvoiceDate"].max()
    rfm = (df.groupby("Customer ID")
             .agg(Recence=("InvoiceDate",
                           lambda s: (date_reference - s.max()).days),
                  Frequence=("Invoice", "nunique"),
                  Montant=("Montant", "sum"))
             .reset_index())
    return rfm, date_reference


def nommer_segments(profils: pd.DataFrame) -> dict:
    """Donne un nom métier à chaque cluster à partir de son profil RFM.

    Les numéros de cluster changent selon l'initialisation : on les nomme
    donc par leurs caractéristiques (voir compte rendu, section 7).
    """
    noms = {}
    mediane_r = profils["R_moyen"].median()
    mediane_f = profils["F_moyen"].median()
    mediane_m = profils["M_moyen"].median()

    # 1. Clients perdus : récence maximale avec une fréquence faible.
    candidats = profils[profils["F_moyen"] < mediane_f]
    if len(candidats):
        noms[candidats["R_moyen"].idxmax()] = "Clients perdus (churn)"

    # 2. Très gros comptes : les deux montants moyens les plus élevés.
    restants = [c for c in profils.index if c not in noms]
    par_montant = profils.loc[restants, "M_moyen"].sort_values(ascending=False)
    etiquettes = ["Clients exceptionnels (gros revendeurs)",
                  "Très grands comptes"]
    for rang, cluster in enumerate(par_montant.index[:2]):
        if par_montant[cluster] > 3 * mediane_m:
            noms[cluster] = etiquettes[rang]

    # 3. VIP : meilleure fréquence parmi les clients récents.
    recents = [c for c in profils.index
               if c not in noms and profils.loc[c, "R_moyen"] <= mediane_r]
    if recents:
        noms[profils.loc[recents, "F_moyen"].idxmax()] = "Clients VIP fidèles"

    # 4. Le reste : clients réguliers.
    for cluster in profils.index:
        noms.setdefault(cluster, "Clients réguliers")
    return noms


@st.cache_data(show_spinner="Segmentation KMeans en cours…")
def segmenter(chemin: str):
    """Normalise les variables RFM puis applique KMeans (k = 5)."""
    rfm, date_reference = calculer_rfm(chemin)
    X = StandardScaler().fit_transform(
        rfm[["Recence", "Frequence", "Montant"]].values)
    modele = KMeans(n_clusters=NB_CLUSTERS, random_state=GRAINE, n_init=10)
    rfm = rfm.copy()
    rfm["Cluster"] = modele.fit_predict(X)

    profils = (rfm.groupby("Cluster")
                  .agg(Nb_clients=("Recence", "size"),
                       R_moyen=("Recence", "mean"),
                       F_moyen=("Frequence", "mean"),
                       M_moyen=("Montant", "mean"),
                       CA=("Montant", "sum")))
    noms = nommer_segments(profils)
    profils["Segment"] = [noms[c] for c in profils.index]
    profils["Part_clients_%"] = 100 * profils["Nb_clients"] / len(rfm)
    profils["Part_CA_%"] = 100 * profils["CA"] / profils["CA"].sum()
    profils = profils[["Segment", "Nb_clients", "Part_clients_%", "R_moyen",
                       "F_moyen", "M_moyen", "Part_CA_%"]]
    profils = profils.sort_values("M_moyen", ascending=False).round(1)
    return rfm, profils, date_reference


@st.cache_data(show_spinner="Calcul des règles d'association…")
def calculer_regles(chemin: str, min_support: float, min_confiance: float):
    """Règles d'association sur les paniers (FP-Growth simplifié).

    On compte les articles fréquents puis les paires fréquentes : c'est
    équivalent à un FP-Growth limité aux règles d'une seule prémisse, avec
    les mêmes seuils que le notebook (support 2 %, confiance 0,3).
    """
    df = charger_transactions(chemin)

    paniers = [p for p in df.groupby("Invoice")["StockCode"].apply(set)
               if len(p) > 1]
    nb_paniers = len(paniers)
    seuil = min_support * nb_paniers

    compte_items = Counter()
    for panier in paniers:
        compte_items.update(panier)
    frequents = {article for article, compte in compte_items.items()
                 if compte >= seuil}

    compte_paires = Counter()
    for panier in paniers:
        articles = sorted(a for a in panier if a in frequents)
        compte_paires.update(combinations(articles, 2))

    libelles = (df.groupby("StockCode")["Description"]
                  .agg(lambda s: s.dropna().astype(str).mode().iloc[0]
                       if len(s.dropna()) else "")
                  .to_dict())

    regles = []
    for (a, b), support_paire in compte_paires.items():
        if support_paire < seuil:
            continue
        for antecedent, consequent in ((a, b), (b, a)):
            confiance = support_paire / compte_items[antecedent]
            if confiance < min_confiance:
                continue
            lift = confiance / (compte_items[consequent] / nb_paniers)
            regles.append({
                "Antécédent": libelles.get(antecedent, antecedent),
                "Conséquent": libelles.get(consequent, consequent),
                "Support": support_paire / nb_paniers,
                "Confiance": confiance,
                "Lift": lift,
            })

    colonnes = ["Antécédent", "Conséquent", "Support", "Confiance", "Lift"]
    if not regles:
        return pd.DataFrame(columns=colonnes), nb_paniers
    regles = (pd.DataFrame(regles)
              .sort_values(["Confiance", "Lift"], ascending=False)
              .reset_index(drop=True))
    return regles, nb_paniers


# ---------------------------------------------------------------------------
# Mise en forme et barre latérale
# ---------------------------------------------------------------------------
def livres(valeur: float) -> str:
    """Montant en livres sterling (devise du jeu de données)."""
    return f"{valeur:,.0f} £".replace(",", " ")


def nombre(valeur: float) -> str:
    return f"{valeur:,.0f}".replace(",", " ")


def barre_laterale() -> str:
    """Affiche la barre latérale et renvoie le chemin du fichier de données."""
    if "chemin_donnees" not in st.session_state:
        st.session_state["chemin_donnees"] = CHEMIN_DEFAUT
    with st.sidebar:
        st.header("Données")
        st.text_input("Fichier de transactions (CSV)", key="chemin_donnees")
        st.caption("Export nettoyé du notebook PySpark. Le nettoyage est "
                   "réappliqué au chargement.")
        st.divider()
        st.caption(f"Segmentation : KMeans, k = {NB_CLUSTERS}, "
                   f"graine {GRAINE}.\n\n"
                   f"Règles : support ≥ {MIN_SUPPORT:.0%}, "
                   f"confiance ≥ {MIN_CONFIANCE:.2f}.")
        st.caption("Projet de fin de module Big Data — Nohaila Lahyani.")
    return st.session_state["chemin_donnees"]


def verifier_donnees(chemin: str) -> None:
    """Arrête proprement la page si le fichier de données est absent."""
    if not os.path.exists(chemin):
        st.error(
            f"Fichier introuvable : `{chemin}`.\n\n"
            "Déposez l'export CSV des transactions nettoyées dans le dossier "
            "`data/` du projet, puis indiquez son chemin dans la barre "
            "latérale (ou modifiez `CHEMIN_DEFAUT` en haut de "
            "`dashboard/app.py`).")
        st.stop()


# ---------------------------------------------------------------------------
# Page d'accueil
# ---------------------------------------------------------------------------
def accueil() -> None:
    st.set_page_config(page_title="Projet Big Data — Online Retail II",
                       page_icon="🛒", layout="wide")

    st.title("Tableau de bord — Online Retail II")
    st.caption("Projet de fin de module Big Data · Segmentation RFM (KMeans), "
               "règles d'association (FP-Growth) et ventes · Nohaila Lahyani")

    chemin = barre_laterale()
    verifier_donnees(chemin)

    try:
        df = charger_transactions(chemin)
        rfm, profils, date_reference = segmenter(chemin)
    except ValueError as erreur:
        st.error(f"Le fichier ne peut pas être utilisé : {erreur}")
        st.stop()

    nb_factures = df["Invoice"].nunique()
    ca_total = df["Montant"].sum()
    part_churn = profils.loc[profils["Segment"] == "Clients perdus (churn)",
                             "Part_clients_%"].sum()

    colonnes = st.columns(5)
    colonnes[0].metric("Chiffre d'affaires", livres(ca_total))
    colonnes[1].metric("Clients", nombre(rfm["Customer ID"].nunique()))
    colonnes[2].metric("Factures", nombre(nb_factures))
    colonnes[3].metric("Panier moyen", livres(ca_total / nb_factures))
    colonnes[4].metric("Clients en churn", f"{part_churn:.0f} %")
    st.caption(f"Période analysée : du {df['InvoiceDate'].min():%d/%m/%Y} au "
               f"{date_reference:%d/%m/%Y} · {nombre(len(df))} lignes de vente "
               f"après nettoyage · montants en livres sterling.")

    gauche, droite = st.columns(2)
    with gauche:
        st.markdown("**Chiffre d'affaires par mois**")
        mensuel = (df.assign(Mois=df["InvoiceDate"].dt.to_period("M")
                                          .astype(str))
                     .groupby("Mois")["Montant"].sum())
        st.line_chart(mensuel, height=220)
    with droite:
        st.markdown("**Clients par segment**")
        st.bar_chart(profils.set_index("Segment")["Nb_clients"], height=220)

    st.subheader("Les trois pages du tableau de bord")
    for fichier, titre, icone, description in PAGES:
        gauche, droite = st.columns([1, 4])
        with gauche:
            try:
                st.page_link(fichier, label=titre, icon=icone)
            except Exception:
                st.markdown(f"**{icone} {titre}**")
        with droite:
            st.caption(description)

    with st.expander("Méthode et source des chiffres"):
        st.markdown(
            f"""
**Segmentation RFM.** Chaque client est décrit par sa récence (jours depuis
son dernier achat), sa fréquence (nombre de factures) et son montant total.
Les trois variables sont centrées-réduites (`StandardScaler`) avant KMeans :
sans cela, le montant écraserait la récence et la fréquence dans le calcul
des distances.

**Choix de k.** Scan de silhouette pour k = 2 à 8 dans le notebook
(`ml/evaluation.py`) ; k = {NB_CLUSTERS} retient le meilleur compromis entre
qualité de partition et lisibilité métier.

**Règles d'association.** Chaque facture devient un panier (ensemble des
codes produit) ; seuls les paniers de plus d'un article sont gardés. Le
support mesure la fréquence du motif, la confiance la probabilité du
conséquent sachant l'antécédent, et le lift l'écart au hasard.

**Source des chiffres.** Notebook Colab, PySpark 4.2.1, jeu Online Retail II
(UCI 502) : 1 067 371 lignes brutes, 805 549 après nettoyage, 5 878 clients,
33 897 paniers. Les pages recalculent ces indicateurs avec scikit-learn :
les segments sont identiques, les effectifs peuvent varier de quelques
clients selon l'initialisation de KMeans.
"""
        )


if __name__ == "__main__":
    accueil()
