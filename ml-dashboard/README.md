 Partie ML & Dashboard — Nohaila Lahyani

## Périmètre
- Segmentation clients (RFM + KMeans) sur Online Retail II
- Règles d'association (FP-Growth) pour les ventes croisées
- Dashboard Streamlit de restitution

## Données
Online Retail II (UCI), 1 067 371 lignes brutes.
Après nettoyage : 805 549 lignes, 5 878 clients, données jusqu'au 2011-12-09.

## Segmentation
Variables RFM standardisées (StandardScaler), choix de k par coefficient de silhouette. k = 5 retenu.

## Churn
1 929 clients sur 5 878 (environ 33 %) classés à risque.

## Ventes croisées
33 897 paniers analysés avec FP-Growth. Règles principales : variantes de couleur d'un même article, confiance environ 0,80.

## Fichiers
- dashboard.py : application Streamlit
