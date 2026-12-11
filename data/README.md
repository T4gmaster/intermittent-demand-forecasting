# Data

The data are **not published**. They come from a private company dataset made available for the seminar paper; the notebook reads `data/sku_norm_selected_100.rds`.

**Layout the notebook expects** (one row per SKU and week; 100 SKUs, 40 weeks each, plus about 179 pre-computed feature columns):

| column | meaning |
|---|---|
| `sku_code` | product (stock keeping unit) identifier |
| `weekIndex` | index of the observed week |
| `sku_code_prefix` | product the SKU belongs to |
| `demand` | ordered units in that week (target) |
| `adi`, `cvDemand_sku`, `cv2` | average demand interval, coefficient of variation of the SKU |
| `priceMeanAllTime_sku`, `hasPromotion_sku`, `weeksSinceLastOrder_sku`, `weeksSinceLastOrder_product` | examples of the features used (12–16 per model) |

To try the pipeline on your own data, provide a file with these columns. Files written during a run (predictions, parameters) go to `results/`, which is git-ignored.
