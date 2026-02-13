# CV bullets P11 -- Multi-Asset Exotic & Correlation Modeling

Basé sur les résultats numériques effectifs du projet (156 tests passants,
99% coverage, demo `notebooks/demo.py` reproductible).

---

## Version Standard (3 bullets, à insérer dans la section Projets du CV alternance)

1. **Bibliothèque Python OOP** de pricing multi-actifs (10 produits exotiques :
   worst-of, best-of, rainbow, outperformance, ICBC, basket, quanto, Phoenix
   Autocall) sur **5 sous-jacents corrélés** ; validation MC vs Margrabe (1978)
   et Stulz (1982).

2. Extraction de **corrélation implicite** (Brent) et correlation skew ; stress
   test parallèle de matrice avec repair par **plus proche matrice de
   corrélation (Higham 2002)** via projection de Dykstra.

3. **Worst-of Phoenix Autocallable** (autocall, coupon snowball avec mémoire,
   KI put, variante Twin-Win) avec analyse du risque modèle 3-copules
   (Gaussian / Student-t / Clayton) : prix d'un best-of put OTM **multiplié
   par 10** entre Gaussian et Clayton.

---

## Version Vedette (4 bullets, pour mise en avant du projet)

1. Conception et implémentation d'une **bibliothèque Python OOP** complète de
   pricing multi-actifs (Worst-of, Best-of, Rainbow, Outperformance, ICBC,
   Basket, Quanto, Phoenix Autocall) sur **5 sous-jacents** via simulation
   GBM corrélée par décomposition de Cholesky et Monte Carlo antithétique.

2. Modélisation de la **structure de corrélation** : extraction implicite par
   Brent, correlation skew, stress test multi-shift et **plus proche matrice
   de corrélation (Higham 2002)** par projection de Dykstra pour la
   ré-régularisation de matrices non-PSD.

3. **Worst-of Phoenix Autocallable** (autocall ladder, coupon snowball avec
   mémoire, KI put short, variante Twin-Win) ; analyse du risque modèle par
   3 copules (Gaussian, Student-t, Clayton) avec dérivation rigoureuse des
   **tail dependences asymétriques** (Clayton lambda_L = 0,71, lambda_U = 0
   vs Student-t symétrique 0,16 vs Gaussian 0).

4. **Quanto vanille** : dérivation de l'ajustement de drift via Girsanov,
   implémentation MC vs closed-form (cohérent à 4 SE) et étude de la
   sensibilité au paramètre de corrélation quanto ; **dispersion vega**
   pairwise pour Worst-of call (long correlation, +3,35) vs Best-of call
   (short correlation, -15,64).

---

## Mots-clés Compétences (à intégrer dans la section Compétences)

### Produits dérivés (multi-actifs)

- options de dispersion : worst-of, best-of, rainbow, outperformance, ICBC
- options basket et basket capé
- option quanto
- Worst-of Phoenix Autocallable (snowball, KI put, Twin-Win)

### Méthodes quantitatives

- simulation Monte Carlo multi-actifs corrélée (Cholesky)
- variates antithétiques
- corrélation implicite, correlation skew
- plus proche matrice de corrélation (Higham 2002)
- copules : Gaussian, Student-t, Clayton (Archimédienne)
- frailty sampling de Marshall-Olkin
- tail dependence symétrique / asymétrique
- changement de mesure de Girsanov (quanto drift)

### Mesure et risque modèle

- stress test de matrice de corrélation
- correlation vega, Greeks pairwise
- dispersion vega
- risque modèle Gaussian vs Student-t vs Clayton
- validation par closed-form (Margrabe 1978, Stulz 1982) et intégration
  numérique 2D

---

## Chiffres clés démontrables en entretien

| Mesure | Valeur |
|---|---|
| Nombre de produits implémentés | 10 |
| Sous-jacents simulés (configurable) | 5 |
| Tests pytest | 156 (tous passants) |
| Coverage | 99% |
| Précision MC vs Margrabe/Stulz | dans 4 SE à N = 5e5 paths |
| Higham 2002 sur exemple 3x3 (off-diag attendu) | 0,7607 |
| Phoenix Autocall 3y quarterly (memory vs no-memory) | 0,917 vs 0,900 |
| Twin-Win premium | +14 % vs phoenix basique |
| Stress test rho +/- 0,2 sur worst-of call ATM 1y | 0,26 -> 0,76 -> 1,63 |
| Worst-of call (OTM K=130) Gauss vs Student-t (nu=4) | +124 % |
| Worst-of call (OTM K=130) Gauss vs Clayton (theta=2) | +94 % |
| **Best-of put (OTM K=80) Gauss vs Clayton (theta=2)** | **+1011 %** |
| Worst-of put (OTM K=80) Gauss vs Clayton (theta=2) | -45 % |
| Tail dep Student-t nu=4, rho=0,3 (symétrique) | lambda = 0,16 |
| Tail dep Clayton theta=2 (lambda_L, lambda_U) | (0,71, 0) -- asymétrique |
| Tail dep Gaussian | (0, 0) |
