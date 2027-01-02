# -*- coding: utf-8 -*-
"""
Page « Ventes » du tableau de bord.
===================================

Chiffre d'affaires dans le temps, répartition par pays et produits les plus
vendus. S'appuie sur les transactions nettoyées (voir dashboard/app.py).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st  # noqa: E402

from app import (  # noqa: E402
    barre_laterale, charger_transactions, livres, nombre, verifier_donnees,
)


def render() -> None:
    st.set_page_config(page_title="Ventes — Projet Big Data",
                       page_icon="📈", layout="wide")
    st.title("📈 Ventes")
    st.caption("Évolution du chiffre d'affaires, pays et produits les plus "
               "vendus (Online Retail II, montants en livres sterling).")

    chemin = barre_laterale()
    verifier_donnees(chemin)
    df = charger_transactions(chemin)

    # --- Indicateurs clés -------------------------------------------------
    nb_factures = df["Invoice"].nunique()
    ca_total = df["Montant"].sum()
    colonnes = st.columns(5)
    colonnes[0].metric("Chiffre d'affaires", livres(ca_total))
    colonnes[1].metric("Factures", nombre(nb_factures))
    colonnes[2].metric("Clients", nombre(df["Customer ID"].nunique()))
    colonnes[3].metric("Produits", nombre(df["StockCode"].nunique()))
    colonnes[4].metric("Panier moyen", livres(ca_total / nb_factures))
    st.caption(f"Du {df['InvoiceDate'].min():%d/%m/%Y} au "
               f"{df['InvoiceDate'].max():%d/%m/%Y} · "
               f"{nombre(len(df))} lignes de vente.")

    # --- Évolution mensuelle ---------------------------------------------
    st.subheader("Chiffre d'affaires par mois")
    mensuel = (df.assign(Mois=df["InvoiceDate"].dt.to_period("M").astype(str))
                 .groupby("Mois")
                 .agg(CA=("Montant", "sum"),
                      Factures=("Invoice", "nunique"))
                 .reset_index())
    st.line_chart(mensuel.set_index("Mois")["CA"], height=280)
    st.caption("Le pic de fin d'année correspond aux fêtes : c'est un "
               "commerce d'articles cadeaux.")

    gauche, droite = st.columns(2)
    with gauche:
        st.markdown("**Nombre de factures par mois**")
        st.bar_chart(mensuel.set_index("Mois")["Factures"], height=240)
    with droite:
        st.markdown("**Panier moyen par mois**")
        panier = mensuel.assign(Panier=mensuel["CA"] / mensuel["Factures"])
        st.bar_chart(panier.set_index("Mois")["Panier"], height=240)

    # --- Pays -------------------------------------------------------------
    st.subheader("Les dix pays qui pèsent le plus")
    par_pays = (df.groupby("Country")
                  .agg(CA=("Montant", "sum"),
                       Clients=("Customer ID", "nunique"))
                  .sort_values("CA", ascending=False)
                  .head(10)
                  .reset_index())
    par_pays["Part"] = 100 * par_pays["CA"] / ca_total
    gauche, droite = st.columns([1, 1])
    with gauche:
        graphique = par_pays.assign(
            Pays=par_pays["Country"].str.slice(0, 18)).set_index("Pays")["CA"]
        try:
            st.bar_chart(graphique, horizontal=True, height=300)
        except TypeError:                     # anciennes versions de Streamlit
            st.bar_chart(graphique, height=300)
    with droite:
        st.dataframe(
            par_pays.assign(
                CA=par_pays["CA"].round(0),
                Part=par_pays["Part"].round(1),
            ).rename(columns={"Country": "Pays", "Part": "% du CA"}),
            hide_index=True)

    # --- Produits ---------------------------------------------------------
    st.subheader("Les dix produits qui rapportent le plus")
    par_produit = (df.groupby(["StockCode", "Description"])
                     .agg(CA=("Montant", "sum"),
                          Quantite=("Quantity", "sum"))
                     .sort_values("CA", ascending=False)
                     .head(10)
                     .reset_index())
    st.dataframe(
        par_produit.assign(CA=par_produit["CA"].round(0),
                           Description=par_produit["Description"].str.slice(0, 45)
                           ).rename(columns={"StockCode": "Code",
                                             "Description": "Produit",
                                             "Quantite": "Quantité"}),
        hide_index=True)
    st.caption("Les codes produit sont ceux du jeu de données ; les libellés "
               "sont ceux de la colonne Description.")


if __name__ == "__main__":
    render()
