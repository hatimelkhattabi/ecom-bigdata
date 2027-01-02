# -*- coding: utf-8 -*-
"""
Page « Clients » du tableau de bord.
====================================

Segmentation RFM : cinq profils de clients, leur poids en nombre de clients
et en chiffre d'affaires, et la lecture métier de chacun.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st  # noqa: E402

from app import (  # noqa: E402
    INTERPRETATIONS, barre_laterale, charger_transactions, livres, nombre,
    segmenter, verifier_donnees,
)


def render() -> None:
    st.set_page_config(page_title="Clients — Projet Big Data",
                       page_icon="👥", layout="wide")
    st.title("👥 Clients — segmentation RFM")
    st.caption("KMeans sur les variables Récence / Fréquence / Montant "
               "normalisées, k = 5 (voir compte rendu, sections 4 à 7).")

    chemin = barre_laterale()
    verifier_donnees(chemin)
    charger_transactions(chemin)          # pour l'erreur de fichier, en amont
    rfm, profils, date_reference = segmenter(chemin)

    part_churn = profils.loc[profils["Segment"] == "Clients perdus (churn)",
                             "Part_clients_%"].sum()
    part_vip = profils.loc[profils["Segment"] == "Clients VIP fidèles",
                           "Part_CA_%"].sum()

    colonnes = st.columns(5)
    colonnes[0].metric("Clients segmentés", nombre(len(rfm)))
    colonnes[1].metric("Clients en churn", f"{part_churn:.0f} %")
    colonnes[2].metric("CA des VIP", f"{part_vip:.0f} %")
    colonnes[3].metric("Montant moyen", livres(rfm["Montant"].mean()))
    colonnes[4].metric("Récence médiane", f"{rfm['Recence'].median():.0f} j")
    st.caption(f"Récence calculée par rapport au {date_reference:%d/%m/%Y}, "
               f"dernière date du jeu de données.")

    # --- Profil des segments ---------------------------------------------
    st.subheader("Profil des cinq segments")
    affichage = profils.copy()
    affichage["M_moyen"] = affichage["M_moyen"].round(0)
    st.dataframe(
        affichage.rename(columns={
            "Segment": "Segment",
            "Nb_clients": "Clients",
            "Part_clients_%": "% clients",
            "R_moyen": "Récence moy. (j)",
            "F_moyen": "Fréquence moy.",
            "M_moyen": "Montant moy. (£)",
            "Part_CA_%": "% du CA",
        }),
        hide_index=True)

    gauche, droite = st.columns(2)
    with gauche:
        st.markdown("**Nombre de clients par segment**")
        st.bar_chart(profils.set_index("Segment")["Nb_clients"], height=280)
    with droite:
        st.markdown("**Part du chiffre d'affaires (%)**")
        st.bar_chart(profils.set_index("Segment")["Part_CA_%"], height=280)

    # --- Lecture métier ---------------------------------------------------
    st.subheader("Lecture métier")
    for segment in profils["Segment"]:
        ligne = profils[profils["Segment"] == segment].iloc[0]
        st.markdown(
            f"**{segment}** — {nombre(ligne['Nb_clients'])} clients "
            f"({ligne['Part_clients_%']:.1f} % de la base, "
            f"{ligne['Part_CA_%']:.1f} % du CA), récence moyenne "
            f"{ligne['R_moyen']:.0f} jours, fréquence moyenne "
            f"{ligne['F_moyen']:.1f} factures, montant moyen "
            f"{livres(ligne['M_moyen'])}.")
        st.caption(INTERPRETATIONS.get(segment, ""))

    # --- Clients détaillés -------------------------------------------------
    st.subheader("Les dix clients qui dépensent le plus")
    detail = rfm.copy()
    detail["Segment"] = detail["Cluster"].map(
        dict(zip(profils.index, profils["Segment"])))
    st.dataframe(
        detail.sort_values("Montant", ascending=False).head(10)
              .assign(Montant=lambda d: d["Montant"].round(0))
              .rename(columns={"Customer ID": "Client",
                               "Recence": "Récence (j)",
                               "Frequence": "Fréquence",
                               "Montant": "Montant (£)"}),
        hide_index=True)

    st.download_button(
        "Télécharger les clients segmentés (CSV)",
        detail.rename(columns={"Customer ID": "Client",
                               "Recence": "Recence_jours",
                               "Frequence": "Frequence_factures",
                               "Montant": "Montant_livres"})
              .to_csv(index=False).encode("utf-8"),
        file_name="segments_clients.csv",
        mime="text/csv")


if __name__ == "__main__":
    render()
