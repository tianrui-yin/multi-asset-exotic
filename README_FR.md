# Options multi-actifs exotiques & modélisation de la corrélation

Bibliothèque Python orientée objet pour le pricing d'options multi-actifs
avec un focus sur la modélisation de la corrélation : options de dispersion,
Worst-of Phoenix Autocallable, quanto, extraction de la corrélation implicite
et analyse du risque modèle Gaussian vs Student-t.

Projet réalisé pour un Master 2 de Mathématiques de la Modélisation
(Sorbonne Université), dans le cadre d'un portfolio destiné à l'alternance
sell-side (structuring quant, market risk, validation de modèles).

---

## Contenu

| Module | Description |
|---|---|
| `core/` | `MarketParams`, `AssetParams`, utilitaires de corrélation (vérification PSD, Cholesky, plus proche matrice de corrélation - Higham 2002), simulateur GBM multi-actifs (terminal et trajectoire complète, variates antithétiques). |
| `pricers/closed_form` | Black-Scholes, Margrabe (1978), Stulz (1982) call/put sur min/max, quanto vanille. |
| `pricers/mc` | `MCPricer` générique avec `PriceResult` (prix, écart-type, IC 95%). |
| `pricers/implied_corr` | Extraction de corrélation implicite (Brent) + helper de correlation skew. |
| `products/` | `WorstOfCall/Put`, `BestOfCall/Put`, `RainbowExchange`, `OutperformanceOption`, `IndividuallyCappedBasketCall`, `BasketCall`, `QuantoCall/Put`, `WorstOfPhoenixAutocall` (coupon avec mémoire + variante Twin-Win). |
| `copula/` | `GaussianCopula`, `StudentTCopula` avec formules de dépendance de queues. |
| `risk/` | Vega de corrélation, Greeks pairwise, stress test parallèle. |

---

## Stratégie de validation

Chaque pricer Monte Carlo est validé contre un benchmark indépendant :

- formule de **Margrabe (1978)** pour l'option d'échange ;
- formule de **Stulz (1982)** pour les call/put sur le min/max de deux actifs,
  elle-même validée par intégration numérique 2D de la densité log-normale bivariée ;
- **closed-form quanto** dérivée par changement de mesure de Girsanov ;
- **round-trip de corrélation implicite** : prix MC -> rho -> rho recouvré ;
- **cas limites** pour l'autocall (ZCB, redemption immédiate, KI permanent) ;
- **dépendance de queues empirique** vs formule théorique pour la t-copule.

86 tests pytest, tous passants.

---

## Auteur

Tianrui YIN -- M2 Mathématiques Appliquées (parcours Mathématiques de la
modélisation), Sorbonne Université. Candidature alternance sell-side
rentrée 2026.
