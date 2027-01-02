# -*- coding: utf-8 -*-
"""
Page « Produits » du tableau de bord.
=====================================

Produits achetés ensemble : règles d'association calculées sur les paniers
(factures de plus d'un article), avec support, confiance et lift.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st  # noqa: E402

from app import (  # noqa: E402
    MIN_CONFIANCE, MIN_SUPPORT, NB_REGLES, barre_laterale, calculer_regles,
    nombre, verifier_donnees,
)


def render() -> None:
    st.set_page_config(page_title="Produits — Projet Big Data",
                       page_icon="🛒", layout="wide")
    st.title("🛒 Produits — règles d'association")
    st.caption("FP-Growth sur les paniers : quels produits sont achetés "
               "ensemble (voir compte rendu, section 8).")

    chemin = barre_laterale()
    verifier_donnees(chemin)

    with st.sidebar:
        st.divider()
        st.subheader("Seuils des règles")
        min_support = st.number_input("Support minimum", 0.005, 0.20,
                                      MIN_SUPPORT, 0.005, format="%.3f")
        min_confiance = st.number_input("Confiance minimum", 0.10, 0.90,
                                        MIN_CONFIANCE, 0.05, format="%.2f")

    try:
        regles, nb_paniers = calculer_regles(chemin, min_support,
                                             min_confiance)
    except Exception as erreur:
        st.error(f"Calcul des règles impossible : {erreur}")
        st.stop()

    colonnes = st.columns(4)
    colonnes[0].metric("Paniers analysés", nombre(nb_paniers))
    colonnes[1].metric("Règles trouvées", nombre(len(regles)))
    colonnes[2].metric("Support minimum", f"{min_support:.1%}")
    colonnes[3].metric("Confiance minimum", f"{min_confiance:.2f}")
    st.caption("Un panier est une facture contenant plus d'un article "
               "distinct.")

    if regles.empty:
        st.info("Aucune règle ne passe ces seuils. Baissez le support ou la "
                "confiance minimum dans la barre latérale.")
        return

    # --- Meilleures règles -------------------------------------------------
    st.subheader(f"Les {NB_REGLES} règles de confiance la plus élevée")
    top = regles.head(NB_REGLES)
    st.dataframe(
        top.assign(Support=(top["Support"] * 100).round(1),
                   Confiance=top["Confiance"].round(2),
                   Lift=top["Lift"].round(1))
           .rename(columns={"Support": "Support (%)"}),
        hide_index=True)

    graphique = top.head(10).copy()
    # Libellés courts : les libellés complets sont dans le tableau ci-dessus,
    # dans le même ordre.
    graphique["Règle"] = graphique["Antécédent"].str.slice(0, 16)
    st.markdown("**Confiance des dix meilleures règles**")
    try:
        st.bar_chart(graphique.set_index("Règle")["Confiance"],
                     horizontal=True, height=320)
    except TypeError:                         # anciennes versions de Streamlit
        st.bar_chart(graphique.set_index("Règle")["Confiance"], height=320)
    st.caption("Chaque barre correspond à la règle de la même ligne du "
               "tableau ci-dessus (produit de départ, de haut en bas).")

    st.markdown(
        """
**Comment lire ces règles.** La confiance est la probabilité d'acheter le
conséquent quand l'antécédent est dans le panier ; le lift mesure combien
l'association dépasse le hasard (lift = 1 : produits indépendants).

**Résultat principal.** Les règles les plus fortes relient presque toutes
deux variantes d'un même article — deux coloris, parfois deux tailles. Le
client qui choisit un coloris en prend souvent un second : c'est un argument
pour présenter les variantes sur une même page et proposer une remise sur
deux coloris. Les règles entre familles de produits différentes restent
rares à ces seuils.
"""
    )

    st.download_button(
        "Télécharger toutes les règles (CSV)",
        regles.to_csv(index=False).encode("utf-8"),
        file_name="regles_association.csv",
        mime="text/csv")


if __name__ == "__main__":
    render()
