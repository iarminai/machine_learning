# Temporal Graph Learning for Macro-Financial Inflation-Stress Regime Prediction

<p align="center">
  <img alt="Project: Temporal Graph Learning" src="https://img.shields.io/badge/Project-Temporal%20Graph%20Learning-0F172A?style=flat-square&labelColor=020617" />
  <img alt="Module: Advanced Machine Learning" src="https://img.shields.io/badge/Module-Advanced%20Machine%20Learning-1E3A8A?style=flat-square&labelColor=020617" />
  <img alt="Research Area: Macro-Financial Regime Prediction" src="https://img.shields.io/badge/Research%20Area-Macro--Financial%20Regime%20Prediction-1E40AF?style=flat-square&labelColor=020617" />
  <img alt="Domain: Inflation-Stress Detection" src="https://img.shields.io/badge/Domain-Inflation--Stress%20Detection-B91C1C?style=flat-square&labelColor=020617" />
  <img alt="Data: U.S. Quarterly Macro Panel 1959Q1-2009Q3" src="https://img.shields.io/badge/Data-U.S.%20Quarterly%20Macro%20Panel%201959Q1--2009Q3-1D4ED8?style=flat-square&labelColor=020617" />
  <img alt="Methods: Rolling Graphs, Spectral Embeddings, TimeSeriesSplit" src="https://img.shields.io/badge/Methods-Rolling%20Graphs%20%7C%20Spectral%20Embeddings%20%7C%20TimeSeriesSplit-172554?style=flat-square&labelColor=020617" />
  <img alt="Focus: Leakage-Aware Financial AI Evaluation" src="https://img.shields.io/badge/Focus-Leakage--Aware%20Financial%20AI%20Evaluation-991B1B?style=flat-square&labelColor=020617" />
</p>

**Academic Context:** Artificial Intelligence and Data Science  
**Module:** Machine Learning  
**Empirical Context:** Real macro-financial inflation-stress regime prediction using temporal graph learning  
**Document Status:** Submission-ready Markdown research report  

> A leakage-aware empirical study of whether evolving macro-financial graph structure contains out-of-sample information for next-quarter inflation-stress regime prediction.

---

![System architecture](figures/figure_09_tgrl_architecture.png)

## Abstract

This study develops and evaluates a temporal graph-learning framework for forecasting next-quarter U.S. inflation-stress regimes from real macro-financial time-series data. The central research question is whether time-varying dependency structure among macroeconomic and financial variables provides incremental predictive information beyond conventional lagged tabular indicators. Using the quarterly `statsmodels` U.S. macroeconomic dataset, the analysis constructs rolling signed Spearman-correlation graphs over real activity, monetary, labour-market, inflation, and interest-rate variables, transforms each graph into a compact graph-spectral representation, and evaluates supervised classifiers under chronological expanding-window validation with a one-quarter gap. The empirical evidence indicates that graph-derived features carry measurable regime information: the hybrid gradient-boosting model achieves the highest ROC-AUC, while the hybrid graph+tabular logit yields the strongest Brier score. The graph-only model remains competitive against tabular baselines, supporting the methodological claim that macro-financial relational structure is an informative representation for inflation-stress detection. The study is framed strictly as a historical, probabilistic, non-causal machine-learning investigation rather than as a deployable policy or trading system.

**Keywords:** temporal graph learning; macro-financial modelling; inflation stress; spectral graph features; leakage-aware validation; financial artificial intelligence; time-series classification.

---

## 1. Research contribution

This report makes a focused methodological contribution: it tests whether the **time-local relational structure** of macro-financial variables improves inflation-stress prediction when compared with transparent non-graph baselines and stronger machine-learning alternatives. The contribution is empirical, representation-driven, and deliberately conservative in its interpretation.

The study contributes in four ways:

1. It converts a real quarterly macroeconomic panel into a sequence of rolling signed dependency graphs rather than relying only on flat tabular predictors.
2. It encodes each graph through interpretable spectral, topological, and node-strength features.
3. It benchmarks graph-only, tabular-only, hybrid linear, nonlinear hybrid, autoregressive, and persistence models under chronological validation.
4. It reports uncertainty, calibration, threshold robustness, and feature-family importance to avoid overclaiming from a small historical sample.

The signed edge weight between variables $i$ and $j$ is a 16-quarter rolling Spearman rank correlation, zeroed below a magnitude threshold $\tau = 0.35$ (Spearman, 1904):

$$
W_{ij,t} = \rho_s(x_i, x_j;\, t{-}15{:}t) \cdot \mathbf{1}\!\left[ \left|\rho_s(x_i, x_j;\, t{-}15{:}t)\right| \ge 0.35 \right]
$$

The resulting design treats temporal graph structure as a testable representation signal, not as evidence of structural causality.

---

## 2. Data, sample, and empirical setting

The empirical setting is the U.S. quarterly macroeconomic dataset distributed with `statsmodels`. The raw panel contains 203 quarterly observations from 1959Q1 to 2009Q3 and includes national accounts, inflation, interest-rate, money-stock, unemployment, population, and real-interest-rate variables (statsmodels Developers, n.d.; Seabold & Perktold, 2010). The sample spans major U.S. macro-financial regimes, including the Great Inflation and stagflation episode, the Volcker disinflation, the Great Moderation, and the 2007–2009 recession associated with the global financial crisis (Bernanke, 2004; Bryan, 2013; Medley, 2013; National Bureau of Economic Research, n.d.).

| Component | Specification |
|---|---|
| Data source | `statsmodels` U.S. macroeconomic dataset, compiled from FRED and Bureau of Labor Statistics sources |
| Frequency | Quarterly |
| Raw observations | 203 |
| Raw span | 1959Q1–2009Q3 |
| Modelling sample | 187 quarters after lag, graph-window, and target alignment |
| Evaluation span | 1962Q4–2009Q2 |
| Positive-class definition | Next-quarter annualised CPI inflation exceeding 4.25% |
| Positive observations | 70 of 187 modelling observations |
| Positive-class rate | 37.4% |

The use of a real macro-financial dataset is central to the study design. It avoids synthetic artefacts, forces the model to confront structural non-stationarity, and makes the validation protocol materially relevant to financial artificial-intelligence applications.

---

## 3. Scientific formulation

The core prediction target is a binary indicator of next-quarter inflation stress:

$$
y_{t+1} = \mathbb{1}\!\lbrace \mathrm{Inflation}_{t+1} > 4.25\% \rbrace
$$

where the signed edge weight between variables $i$ and $j$ is a 16-quarter rolling Spearman rank correlation, zeroed below a magnitude threshold $\tau = 0.35$ (Spearman, 1904):

$$
W_{ij,t} = \rho_s(x_i, x_j;\ t-15:t) \cdot \mathbf{1}\left[\left|\rho_s(x_i, x_j;\ t-15:t)\right| \geq 0.35\right]
$$

The graph embedding $\phi(G_t)$ is a compact feature vector covering graph-level statistics, density, signed balance, spectral entropy, leading Laplacian eigenvalues, and algebraic connectivity, together with per-node weighted strength centrality; the Laplacian and eigenvalue components are grounded in standard spectral graph analysis (Chung, 1997; von Luxburg, 2007). The full supervised input concatenates three lags of the stationary macro signal with this embedding:

$$
z_t=\bigl[x_t,\,x_{t-1},\,x_{t-2},\,x_{t-3},\,\phi(G_t)\bigr],
$$

and the probabilistic forecasting task estimates:

$$
\hat p_{t+1}=P(y_{t+1}=1\mid z_t).
$$

This formulation ensures that the prediction at quarter $t$ uses only information available at or before quarter $t$, while the target is defined over quarter $t+1$.

---

## 4. Feature engineering and temporal graph representation

The raw macroeconomic variables are converted into stationary or economically interpretable signals before graph construction and supervised learning. Real activity, money, and population variables are transformed using annualised log growth rates; interest-rate, inflation, unemployment, and real-interest-rate variables are retained or differenced where appropriate. The temporal graph is built over a deliberately compact set of eight macro-financial variables to maintain interpretability in a small-sample setting.

| Feature family | Variables or derived signals | Rationale |
|---|---|---|
| Real activity | GDP growth, consumption growth, investment growth | Captures cyclical demand and investment amplification |
| Fiscal and income conditions | Government growth, income growth | Adds public-sector and household-income dynamics |
| Monetary conditions | Money growth, Treasury bill rate, real interest rate | Represents liquidity and rate-channel information |
| Labour market | Unemployment, unemployment change | Captures slack and recessionary stress |
| Inflation dynamics | Inflation, inflation change | Provides direct price-pressure information |
| Graph-spectral state | Density, signed balance, spectral entropy, eigenvalues, algebraic connectivity, node strengths | Encodes evolving dependency structure |

The graph-construction stage produces 188 temporal graph snapshots and 27 graph-derived features. The average graph contains 12.18 active edges, with a mean density of 0.4350, mean graph balance of -0.0431, and mean spectral entropy of 0.4137. These diagnostics indicate that the graph representation is neither trivially sparse nor fully saturated, allowing the model to learn meaningful variation in network structure.

---

## 5. Leakage-aware supervised learning protocol

The supervised panel combines lagged tabular macro-financial signals with graph features aligned at quarter $t$. The final modelling matrix contains 83 predictors: 56 lagged tabular predictors and 27 graph predictors. The target is next-quarter inflation stress, so all feature engineering is aligned to prevent forward-looking information from entering the validation folds.

| Evaluation element | Design choice | Methodological purpose |
|---|---|---|
| Temporal split | Expanding `TimeSeriesSplit` | Preserves chronological ordering |
| Holdout gap | One quarter | Reduces immediate look-ahead contamination |
| Number of folds | 5 | Provides repeated out-of-fold evaluation |
| Evaluation observations | 155 quarters | Scores only chronological validation predictions |
| Decision threshold | 0.50 | Used for confusion-matrix and classification diagnostics |
| Uncertainty method | Moving-block bootstrap | Respects temporal dependence in predictions |
| Bootstrap settings | 80 resamples, 8-quarter block length | Provides conservative interval estimates for small samples |

The design intentionally compares simple baselines against graph-based and hybrid models. This prevents the graph representation from being evaluated only against weak alternatives and strengthens the credibility of any observed incremental signal.

---

## 6. Model families

Six model families are evaluated. Each model corresponds to a distinct scientific role in the experimental design rather than serving only as a leaderboard entry.

| Model family | Input information | Role in the study |
|---|---|---|
| Persistence baseline | Current inflation-stress state | Tests whether recent stress persistence is already sufficient |
| Autoregressive logit | Compact lagged inflation, rate, unemployment signals | Provides a transparent low-dimensional benchmark |
| Tabular ridge logit | All lagged macro-financial predictors | Tests conventional non-graph machine learning |
| Graph-spectral logit | Graph-derived features only | Isolates the standalone value of graph structure |
| Hybrid graph+tabular logit | Lagged macro features plus graph features | Tests transparent feature fusion |
| Hybrid gradient boosting | Lagged macro features plus graph features | Tests nonlinear hybrid interactions |

All learned models are evaluated out of fold. The report therefore emphasises ranking, calibration, robustness, and responsible interpretation rather than single-split optimisation.

---

## 7. Main empirical results

Reported metrics are complementary. ROC-AUC measures ranking performance; average precision summarises precision-recall behaviour under class imbalance; Brier score evaluates probabilistic forecast accuracy; balanced accuracy and F1 summarise thresholded classification behaviour; log loss provides an additional probability-score diagnostic (Brier, 1950; Davis & Goadrich, 2006; Fawcett, 2006).

| Rank | Model | N eval | ROC-AUC [95% CI] | Avg. precision [95% CI] | Brier ↓ | F1 | Bal. accuracy | Log loss ↓ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Hybrid gradient boosting | 155 | 0.859 [0.754, 0.940] | 0.805 [0.660, 0.945] | 0.171 | 0.726 | 0.782 | 0.527 |
| 2 | Hybrid graph+tabular logit | 155 | 0.853 [0.739, 0.937] | 0.792 [0.619, 0.914] | 0.164 | 0.752 | 0.805 | 0.540 |
| 3 | Persistence baseline | 155 | 0.811 [0.676, 0.924] | 0.682 [0.523, 0.863] | 0.167 | 0.748 | 0.801 | 0.518 |
| 4 | Graph-spectral logit | 155 | 0.808 [0.688, 0.895] | 0.789 [0.578, 0.905] | 0.212 | 0.657 | 0.718 | 0.642 |
| 5 | Tabular ridge logit | 155 | 0.798 [0.660, 0.886] | 0.706 [0.516, 0.865] | 0.203 | 0.672 | 0.736 | 0.733 |
| 6 | Autoregressive logit | 155 | 0.731 [0.499, 0.857] | 0.703 [0.459, 0.841] | 0.202 | 0.593 | 0.684 | 0.628 |

The results support three carefully bounded conclusions. First, the best ranking performance is achieved by the hybrid gradient-boosting model, suggesting that nonlinear interactions between lagged macro variables and graph-spectral features are informative. Second, the hybrid graph+tabular logit records the lowest Brier score, indicating the strongest probability calibration among the evaluated models. Third, the graph-spectral logit performs competitively using graph-derived inputs alone, especially in average precision, which provides direct evidence that the temporal dependency graph carries standalone signal.

The evidence does not imply that graph learning universally dominates all simpler alternatives. The persistence baseline remains strong, and confidence intervals are wide because the sample is small and temporally autocorrelated. The appropriate claim is therefore representation-focused: dynamic graph structure provides measurable additional information under chronological, leakage-aware validation.

---

## 8. Visual and diagnostic evidence

### 8.1 Observed macro-financial signal and graph-state dynamics

Fifty years of U.S. quarterly macro-financial history are displayed across four panels: annualised CPI inflation relative to the 4.25% stress threshold, real GDP and investment growth, interest-rate and unemployment conditions, and rolling graph-state summaries. The shaded stagflation and crisis periods show that graph density and spectral entropy respond visibly during historically stressed regimes.

![Macro signal panel](figures/figure_01_macro_signal_panel.png)

### 8.2 Rolling dependency graph at peak inflation stress

At 1979Q4, the quarter of maximum observed CPI inflation in the sample, the rolling Spearman graph displays dense cross-variable connectivity dominated by negative-signed edges. This visual pattern is consistent with a stress regime in which inflation pressure, rate conditions, and real-activity dynamics are tightly coupled.

![Temporal graph snapshot](figures/figure_02_temporal_graph_snapshot.png)

### 8.3 Graph-spectral regime embedding

A two-component PCA projection of the graph-embedding matrix shows partial separation between inflation-stress and normal quarters. Inflation-stress observations appear more frequently toward the distributional extremes of the first principal component, while landmark quarters such as 1974Q4, 1980Q1, and 2008Q4 occupy distinct regions of the embedding space.

![Regime embedding](figures/figure_03_regime_embedding.png)

### 8.4 Leakage-aware model comparison

The model-comparison figure summarises out-of-fold ROC-AUC estimates and uncertainty intervals. The hybrid models occupy the strongest positions, while the graph-only model remains competitive against the tabular ridge logit. This pattern supports the interpretation that graph structure adds complementary information rather than merely reproducing the lagged macro table.

![Model comparison](figures/figure_04_model_comparison.png)

### 8.5 Calibration and probabilistic diagnostics

The reliability diagram compares probability calibration for the persistence baseline, hybrid logit, and graph-spectral logit. The hybrid logit most closely follows the ideal calibration diagonal and records the lowest Brier score. At the 0.50 threshold, the reported confusion matrix contains 77 true negatives, 47 true positives, 21 false positives, and 10 false negatives, indicating a recall-oriented profile suitable for early-warning analysis.

![Calibration and confusion matrix](figures/figure_05_calibration_and_confusion.png)

### 8.6 Dynamic graph structure through macro regimes

Graph density and spectral entropy rise during the Great Inflation/stagflation period, decline after disinflation, remain comparatively subdued through the Great Moderation, and increase again around the 2008 crisis. This temporal behaviour is consistent with the hypothesis that rolling dependency structure reflects macro-financial regime shifts.

![Graph dynamics](figures/figure_06_graph_dynamics.png)

### 8.7 Threshold sensitivity analysis

The inflation-stress threshold is varied across 4.00%, 4.25%, 4.50%, and 4.75%. The hybrid logit remains above 0.82 AUC across thresholds, while the graph-spectral logit remains stable between approximately 0.79 and 0.81. The persistence baseline is more sensitive, especially at the 4.00% threshold.

![Threshold sensitivity](figures/figure_07_threshold_sensitivity.png)

### 8.8 Feature-family grouped permutation importance

Grouped permutation importance on the final chronological holdout block indicates that graph-spectral features provide the largest positive contribution to ROC-AUC. Inflation and rate lags are the next most important group, followed by labour-market lags. Negative grouped importance for graph node-strength and real-activity lags is interpreted cautiously as evidence of substitutability or interference within the fitted hybrid model, not as causal irrelevance.

![Grouped permutation importance](figures/figure_08_grouped_permutation_importance.png)

| Diagnostic | Main implication |
|---|---|
| Macro signal panel | Graph-state summaries visibly co-move with major stress regimes |
| Peak-stress graph snapshot | Inflation-stress periods correspond to dense signed relational structure |
| PCA embedding | Graph features contain low-dimensional regime geometry |
| Model comparison | Hybrid and graph-enhanced models perform competitively under blocked validation |
| Calibration plot | Hybrid logit provides the strongest probability calibration |
| Graph dynamics | Spectral and density measures track regime transitions |
| Threshold sensitivity | Graph-derived signal is not limited to one arbitrary stress threshold |
| Grouped permutation importance | Graph-spectral variables are the strongest positive feature family in the final holdout diagnostic |

---

## 9. Reproducibility and computational audit trail

The analysis is implemented as an executable Jupyter workflow. The notebook loads the public `statsmodels` macroeconomic dataset, constructs stationarised macro-financial signals, builds rolling signed graphs, derives graph-spectral features, aligns the supervised prediction panel, evaluates all model families, estimates moving-block bootstrap intervals, and generates the publication figures.

```bash
python -m pip install -r requirements.txt
jupyter lab notebook.ipynb
```

| Artifact | Purpose |
|---|---|
| Notebook | End-to-end executable analysis and figure generation |
| README / report | Submission-ready scientific narrative and methodological documentation |
| `requirements.txt` | Dependency specification for reproducible execution |
| `figures/` | Publication figures generated directly by the notebook |
| License files | Separate licensing for software and documentation assets |

No hidden data files are required. The dataset is loaded programmatically through `statsmodels`; generated figures are reproducible from the notebook workflow.

---

## 10. Technical stack

| Library | Role |
|---|---|
| NumPy, SciPy | Numerical computation, Spearman correlation, eigendecomposition (Harris et al., 2020; Virtanen et al., 2020) |
| pandas | Time-series data management, alignment, and windowing (McKinney, 2010) |
| scikit-learn | Model pipelines, time-series cross-validation, calibration, permutation importance (Pedregosa et al., 2011) |
| statsmodels | U.S. macro-financial data and auxiliary statistical diagnostics (Seabold & Perktold, 2010; statsmodels Developers, n.d.) |
| NetworkX | Dynamic graph construction, circular layout, and centrality computation (Hagberg et al., 2008) |
| Matplotlib | Publication-style figure generation with consistent palette (Hunter, 2007) |
| Jupyter | Reproducible, cell-by-cell analytical workflow (Kluyver et al., 2016) |

---

## 11. Responsible interpretation and limitations

This project is an advanced applied machine-learning study, not a deployable macro-trading, asset-pricing, or monetary-policy system. The rolling dependency graph is a correlation-based statistical representation and must not be interpreted as encoding causal economic relationships between variables. Macro-financial correlations are structurally non-stationary; the 16-quarter rolling window adapts to local dependency regimes, but it cannot remove model risk arising from structural breaks, changing monetary regimes, measurement revisions, or omitted variables.

The evaluation is limited to a historical U.S. sample ending in 2009Q3. Performance in post-2009 environments, other economies, alternative variable sets, monthly data, real-time vintage data, or live forecasting settings is unknown. The expanding-window design prevents fold-level look-ahead bias, but the project-level design was developed with knowledge of the available sample, so residual research-design optimism cannot be fully excluded. The strongest defensible conclusion is that rolling macro-financial graph structure contains **measurable, reproducible predictive information under chronological, leakage-aware validation**. It is not a guarantee of forward-looking performance in unseen regimes.

---

## 12. Submission-readiness statement

The report is structured to meet the expectations of a rigorous academic machine-learning submission: it states a precise research question, defines the target mathematically, explains the graph representation, documents leakage-aware validation, benchmarks against meaningful baselines, reports uncertainty and calibration, provides visual diagnostics, and includes a responsible interpretation of limits. The narrative is intentionally balanced: tables communicate design and empirical results, figures support diagnostic interpretation, code blocks provide reproducibility, and bullet points are used only where they improve readability.

---

## References

Bernanke, B. S. (2004, February 20). *The Great Moderation* [Speech]. Board of Governors of the Federal Reserve System. https://www.federalreserve.gov/boarddocs/speeches/2004/20040220/

Breiman, L. (2001). Random forests. *Machine Learning, 45*, 5–32. https://doi.org/10.1023/A:1010933404324

Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review, 78*(1), 1–3. https://doi.org/10.1175/1520-0493(1950)078%3C0001:VOFEIT%3E2.0.CO;2

Bryan, M. F. (2013, November 22). *The Great Inflation*. Federal Reserve History. https://www.federalreservehistory.org/essays/great-inflation

Chung, F. R. K. (1997). *Spectral graph theory*. American Mathematical Society. https://www.ams.org/books/cbms/092/

Davis, J., & Goadrich, M. (2006). The relationship between Precision-Recall and ROC curves. In *Proceedings of the 23rd International Conference on Machine Learning* (pp. 233–240). Association for Computing Machinery. https://doi.org/10.1145/1143844.1143874

Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters, 27*(8), 861–874. https://doi.org/10.1016/j.patrec.2005.10.010

Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189–1232. https://doi.org/10.1214/aos/1013203451

Hagberg, A. A., Schult, D. A., & Swart, P. J. (2008). Exploring network structure, dynamics, and function using NetworkX. In G. Varoquaux, T. Vaught, & J. Millman (Eds.), *Proceedings of the 7th Python in Science Conference* (pp. 11–15). https://doi.org/10.25080/TCWV9851

Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., Cournapeau, D., Wieser, E., Taylor, J., Berg, S., Smith, N. J., Kern, R., Picus, M., Hoyer, S., van Kerkwijk, M. H., Brett, M., Haldane, A., del Río, J. F., Wiebe, M., Peterson, P., Gérard-Marchant, P., Sheppard, K., Reddy, T., Weckesser, W., Abbasi, H., Gohlke, C., & Oliphant, T. E. (2020). Array programming with NumPy. *Nature, 585*, 357–362. https://doi.org/10.1038/s41586-020-2649-2

Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering, 9*(3), 90–95. https://doi.org/10.1109/MCSE.2007.55

Kluyver, T., Ragan-Kelley, B., Pérez, F., Granger, B., Bussonnier, M., Frederic, J., Kelley, K., Hamrick, J., Grout, J., Corlay, S., Ivanov, P., Avila, D., Abdalla, S., & Willing, C. (2016). Jupyter Notebooks: A publishing format for reproducible computational workflows. In F. Loizides & B. Schmidt (Eds.), *Positioning and power in academic publishing: Players, agents and agendas* (pp. 87–90). IOS Press. https://doi.org/10.3233/978-1-61499-649-1-87

Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics, 17*(3), 1217–1241. https://doi.org/10.1214/aos/1176347265

McKinney, W. (2010). Data structures for statistical computing in Python. In S. van der Walt & J. Millman (Eds.), *Proceedings of the 9th Python in Science Conference* (pp. 56–61). https://doi.org/10.25080/Majora-92bf1922-00a

Medley, B. (2013, November 22). *Volcker's announcement of anti-inflation measures*. Federal Reserve History. https://www.federalreservehistory.org/essays/anti-inflation-measures

National Bureau of Economic Research. (n.d.). *US business cycle expansions and contractions*. Retrieved May 15, 2026, from https://www.nber.org/research/data/us-business-cycle-expansions-and-contractions

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., VanderPlas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*(85), 2825–2830. https://www.jmlr.org/papers/v12/pedregosa11a.html

scikit-learn developers. (n.d.-a). *TimeSeriesSplit*. scikit-learn 1.8.0 documentation. Retrieved May 15, 2026, from https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html

scikit-learn developers. (n.d.-b). *permutation_importance*. scikit-learn 1.8.0 documentation. Retrieved May 15, 2026, from https://scikit-learn.org/stable/modules/generated/sklearn.inspection.permutation_importance.html

Seabold, S., & Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with Python. In S. van der Walt & J. Millman (Eds.), *Proceedings of the 9th Python in Science Conference*. https://doi.org/10.25080/Majora-92bf1922-011

Spearman, C. (1904). The proof and measurement of association between two things. *The American Journal of Psychology, 15*(1), 72–101. https://doi.org/10.2307/1412159

statsmodels Developers. (n.d.). *United States macroeconomic data*. statsmodels 0.14.6 documentation. Retrieved May 15, 2026, from https://www.statsmodels.org/stable/datasets/generated/macrodata.html

Virtanen, P., Gommers, R., Oliphant, T. E., Haberland, M., Reddy, T., Cournapeau, D., Burovski, E., Peterson, P., Weckesser, W., Bright, J., van der Walt, S. J., Brett, M., Wilson, J., Millman, K. J., Mayorov, N., Nelson, A. R. J., Jones, E., Kern, R., Larson, E., Carey, C. J., Polat, İ., Feng, Y., Moore, E. W., VanderPlas, J., Laxalde, D., Perktold, J., Cimrman, R., Henriksen, I., Quintero, E. A., Harris, C. R., Archibald, A. M., Ribeiro, A. H., Pedregosa, F., van Mulbregt, P., & SciPy 1.0 Contributors. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods, 17*, 261–272. https://doi.org/10.1038/s41592-019-0686-2

von Luxburg, U. (2007). A tutorial on spectral clustering. *Statistics and Computing, 17*, 395–416. https://doi.org/10.1007/s11222-007-9033-z


## Licence

This repository uses a dual-licence structure:

- Code, notebooks, scripts, configuration files, executable components, and original software materials are licensed under the MIT Licence. See `LICENSE.md`.
- README text, documentation, research explanations, methodological descriptions, diagrams, tables, figures, and other written or visual materials are licensed under the Creative Commons Attribution-NonCommercial 4.0 International Licence (CC BY-NC 4.0). See `LICENSE.md`.

External datasets, APIs, third-party libraries, package dependencies, academic papers, badges, images, trademarks, and source materials remain subject to their own licences and terms of use. This repository does not relicense third-party materials.