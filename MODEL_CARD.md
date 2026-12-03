# Model Card — opcvm-flux-collecte

## Résumé
- **Modèle retenu (alias `production`)** : `mediane` — version 4 du registre MLflow.
- **Tâche** : prédire, pour chaque catégorie d'OPCVM, la collecte nette de la semaine suivante (souscriptions − rachats),
  exprimée en **% de l'actif net de la période précédente**.
- **Décision de la comparaison** : GARDER la production — le staging ne gagne pas sur le score au-delà de la tolérance.

## Usage prévu et hors usage
- Prévoir l'ordre de grandeur des flux hebdomadaires par catégorie pour du suivi et de la planification.
- **Hors usage** : conseil en investissement, décision d'achat ou de vente de parts, prévision sur une catégorie absente des données.

## Données
- Source : statistiques hebdomadaires OPCVM de l'AMMC, publiées sur data.gov.ma (version des données : empreinte DVC `d680922d712309845d4742ad33f5db01`).
- 45 fichiers hebdomadaires, du 2026-01-02 au 2026-11-13, 6 catégories, 270 lignes.
- Variables connues à la date de prédiction uniquement (collecte récente, performance de l'indice, part de marché, calendrier de la semaine à prédire).

## Découpage (chronologique, sans mélange)
| Jeu | Semaines | Période |
|---|---|---|
| Entraînement | 23 | 2026-01-16 → 2026-07-17 |
| Validation (choix du modèle) | 8 | 2026-07-24 → 2026-09-11 |
| Test (rapporté une seule fois, ne sert pas à choisir) | 8 | 2026-09-18 → 2026-11-09 |

## Performances (erreur absolue moyenne, en points de % de l'actif net ; plus petit = mieux)
| | Naïf | Production (mediane) | Staging (flaml) |
|---|---|---|---|
| Validation | 3.464 | 2.297 | — |
| **Test** | 4.663 | **2.895** | 2.794 |

En milliards de MAD, l'erreur moyenne sur le test est de 2.74 Mds par catégorie et par semaine.

Erreur sur le test par catégorie (production, points de %) :

| Catégorie | Production | Naïf |
|---|---|---|
| Actions | 0.386 | 0.456 |
| Contractuel | 5.982 | 10.845 |
| Diversifiés | 0.471 | 0.580 |
| Monétaire | 6.333 | 10.880 |
| Obligations CT | 3.966 | 4.885 |
| Obligations MLT | 0.234 | 0.329 |

## Comparaison sur quatre axes (production contre staging)
| Axe | Production | Staging | Vainqueur |
|---|---|---|---|
| Score (test) | 2.895 | 2.794 | égalité |
| Latence p95 (ms) | 3.24 | 20.30 | production |
| Taille (Ko) | 6.1 | 13.4 | production |
| Explicabilité (1 = lisible) | 1 | 3 | production |

Règle fixée avant de regarder le test : le challenger remplace la production s'il gagne sur le score au-delà de la tolérance
(5 %) et perd sur au plus un autre axe.

## Ce que regarde le modèle (importance par permutation, validation)
Hausse de l'erreur quand la variable est mélangée : categorie (+0.017), cible_t (+0.000), cible_t-1 (+0.000). Les valeurs détaillées et les figures SHAP du challenger sont dans
`reports/explain.json` et `reports/figures/`.

## Limites et risques connus
- **Peu d'historique** : 45 semaines seulement, dont 8 pour le test. L'incertitude sur les chiffres ci-dessus est importante.
- **Fins de trimestre** : les volumes de souscriptions et de rachats y sont nettement plus élevés ; ces semaines sont rares dans les données.
- **Semaines irrégulières** : jours fériés (fichiers décalés) et au moins une semaine absente ; les variables passées ne sont utilisées
  que si l'écart entre deux fichiers reste raisonnable (`max_jours_periode_lag` = 11 jours).
- **Dérive** : un changement de régime du marché ou de la publication AMMC dégraderait le modèle sans prévenir ; suivre l'erreur réelle chaque semaine.
- **Gain à relativiser** : sur le test, le modèle retenu réduit l'erreur de 38 % par rapport à la baseline naïve; avec si peu de semaines, un écart faible entre deux modèles n'est pas démontré.

## Précautions techniques
- Modèle sérialisé avec `cloudpickle` : le recharger avec des versions compatibles (ici Python 3.10.10, scikit-learn 1.7.2, MLflow 3.18.0).
- Chargement toujours par alias : `models:/opcvm-flux-collecte@production` (jamais par numéro de version).
- Traçabilité : commit Git `b5ae202`, graine 42, paramètres dans `params.yaml`.
