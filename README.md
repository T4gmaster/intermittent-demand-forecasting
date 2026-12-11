# intermittent-demand-forecasting

**Ten forecasting methods, statistical and machine learning, tested on intermittent demand of 100 pharmacy products.** Gradient boosting was most accurate (RMSSE 0.68). The simple statistical method ADIDA (0.82) matched a neural network and SVR. Four methods were worse than a naive forecast. *Method family does not decide, the data does.*

Seminar paper by Luc Becker, University of Würzburg, Chair of Logistics and Quantitative Methods, September 2021 (grade 1.3 on the German scale, where 1.0 is the best). Archival snapshot: the code is the 2021 Colab version and is not meant to be re-run as is. **The dataset is not included** (see [data/README.md](data/README.md)).

## Abstract

The paper compares ten forecasting methods on weekly demand of 100 intermittent products of a pharmacy-ordering platform: five statistical (moving average, SES, Croston, ADIDA, iMAPA) and five machine learning methods (KNN, random forest, SVR, MLP, gradient boosting). With a rolling one-step forecast and three scale-free error measures (RMSSE, AMSE, sME), gradient boosting is the most accurate method, while ADIDA and Croston compete with the machine learning methods, especially for very sparse demand. Errors rise with the intermittency of the series for all methods, but unevenly: some methods deteriorate sharply, gradient boosting only slightly. The full paper (German) is in [paper/](paper/).

## Key findings

### 1. The method family does not decide

Both groups contain methods that beat the naive forecast and methods that do not (ML: GBT 0.68, KNN 1.73; statistical: ADIDA 0.82, SES 2.59). Gradient boosting trees (GBT) rank first on all three error measures (RMSSE 0.68, AMSE 0.42, sME 0.02). ADIDA is second on RMSSE and AMSE and on par with the neural network (MLP) and support vector regression (SVR). KNN, SES, iMAPA and the optimised moving average are worse than the naive forecast.

<p align="center">
  <img src="figures/1_rmsse_by_method.png" width="760" alt="Bar chart of mean RMSSE per method. GBT 0.68, ADIDA 0.82, MLP 0.82, SVR 0.82, RF 0.84, Croston 0.94, KNN 1.73, SES 2.59, iMAPA 2.71, MA-opt 2.88. Machine learning methods are blue, statistical methods grey.">
</p>

### 2. The more intermittent the demand, the more methods fall behind, but GBT barely moves

Products are grouped by average demand interval (ADI, the mean number of weeks between non-zero orders). From the least to the most intermittent group, SES errors triple (RMSSE 1.89 → 5.77) while GBT rises by 18 % (0.65 → 0.77). GBT is best in every group; the chart shows five of the ten methods.

<p align="center">
  <img src="figures/2_rmsse_by_intermittency.png" width="760" alt="Line chart of mean RMSSE in three ADI groups for SES, KNN, Croston, ADIDA and GBT. SES rises from 1.89 to 5.77, KNN from 1.57 to 2.96, Croston from 0.87 to 1.09, ADIDA from 0.77 to 0.92, GBT from 0.65 to 0.77.">
</p>

The charts are redrawn from the result tables of the paper ([paper/](paper/), German). The values are typed into `scripts/make_figures.py`, because the underlying data cannot be published.

## Scope and limits

- **One dataset, 100 products, 8 test weeks each; the last ADI group has only 19 products.** The ranking of methods is what this data shows, not a general law (no free lunch).
- **No significance test.** Differences like ADIDA vs MLP vs SVR (0.82 each) are within rounding.
- **Mean errors hide spread.** The paper shows per-product boxplots; Croston's bias is small on average but varies as much as the moving average's.
- **Not reproducible without the data.** Only the error measures are tested; the figures are redrawn from the paper's tables.

## Method

| | |
|---|---|
| Data | weekly demand of 100 SKUs of a pharmacy-ordering platform in Southeast Asia, calendar week 31/2019 to 18/2020, 40 weekly observations per SKU; 179 pre-built features |
| Selection | SKUs with an average demand interval ADI ≥ 4/3 (Syntetos & Boylan 2005): 519 products (28 % of all) qualify; of these the 100 with the highest total sales |
| Split | first 80 % of each series for training (32 weeks), last 20 % for testing (8 weeks); rolling one-step forecast, the model is refitted after each new observation |
| Statistical methods | moving average (window optimised per product), SES, Croston, ADIDA, iMAPA; SBA is additionally computed in the notebook; R package `tsintermittent` (which loads `MAPA`) called through `rpy2` |
| Machine learning | k-nearest neighbours, random forest, support vector regression, multilayer perceptron (a custom loss function was also tried, see notebook), gradient boosting trees; 12–16 features chosen by feature importance |
| Error measures | RMSSE, AMSE, sME (Hyndman & Koehler 2006; Doszyn 2019), implemented in [`idforecast/metrics.py`](idforecast/metrics.py) |

## What can be run

```bash
pip install -r requirements.txt
pytest                      # error measures; checks they equal the notebook's definitions
python scripts/make_figures.py   # redraws the figures from the paper's tables
```

The notebook [`notebooks/01_intermittent_demand_models.ipynb`](notebooks/01_intermittent_demand_models.ipynb) needs the unpublished dataset in `data/` and R with `rpy2`. Its outputs that showed data were removed; product IDs in the code are replaced by `SKU-0001`.

## Repository structure

```
idforecast/    error measures (RMSSE, AMSE, sME), ADI, CV², demand classification
notebooks/     the original analysis, cleaned (no data, no product IDs)
paper/         the seminar paper (German)
figures/       charts for the README
scripts/       figure generation
tests/         metric tests, incl. equality with the notebook's functions
data/          schema only
```

## License

Code under the [MIT License](LICENSE). The seminar paper is © Luc Becker. The underlying data belong to the data provider and are not part of this repository.

## Citation

> Becker, L. (2021). *Vergleich von statistischen Verfahren gegenüber Machine Learning für Intermittent Demand* (Comparison of statistical methods and machine learning for intermittent demand). Seminar paper, University of Würzburg.
