# Performance metrics of a presence/pseudo-absence classifier

Computes, for a fitted binary classifier of the `tidymodels` family, the
metrics of the confusion matrix and of the continuous prediction on the
training and on the test partition, and the difference between both
(train minus test). It is the function used in the workflow of the
package to evaluate each algorithm internally (see the vignettes).

## Usage

``` r
metrics_class(test, ml, train, ml_title, metrics_data)
```

## Arguments

- test:

  Data frame (or `sf` object) with the test partition. It must contain
  the outcome `class`, a factor with levels `presence` and `pseudoabs`,
  and the predictors used by the model.

- ml:

  A fitted `workflow` (see
  [`workflows::workflow()`](https://workflows.tidymodels.org/reference/workflow.html)),
  whose [`predict()`](https://rdrr.io/r/stats/predict.html) method
  returns the class (`.pred_class`) and the probabilities
  (`.pred_presence`, `.pred_pseudoabs`).

- train:

  Data frame (or `sf` object) with the training partition, with the same
  columns as `test`.

- ml_title:

  Character. Title of the table when `metrics_data = FALSE`.

- metrics_data:

  Logical. If `TRUE`, the function returns the metrics as a tibble; if
  `FALSE`, as a formatted `gt` table with `ml_title` as title.

## Value

If `metrics_data = TRUE`, a tibble with the columns `.metric`,
`.estimator`, `train`, `test` and `difference`. If
`metrics_data = FALSE`, a `gt` table with the same content, with the
main metrics in bold.

## Details

The class metrics are those of
[`yardstick::conf_mat()`](https://yardstick.tidymodels.org/reference/conf_mat.html)
summarised with [`summary()`](https://rdrr.io/r/base/summary.html): the
confusion matrix is built with the predicted class and the observed
`class`, taking `presence` as the event. They include, among others,
`sens` (sensitivity), `spec` (specificity), `accuracy` and
`bal_accuracy`. To these are added:

- `auc`:

  Area under the ROC curve
  ([`Metrics::auc()`](https://rdrr.io/pkg/Metrics/man/auc.html)).

- `BCI`:

  Continuous Boyce index
  ([`tidysdm::boyce_cont_vec()`](https://evolecolgroup.github.io/tidysdm/reference/boyce_cont.html)).

- `Brier Score`:

  Brier score
  ([`yardstick::brier_class_vec()`](https://yardstick.tidymodels.org/reference/brier_class.html)).

- `AUC PR`:

  Area under the precision-recall curve
  ([`yardstick::pr_auc_vec()`](https://yardstick.tidymodels.org/reference/pr_auc.html)).

- `TSS`:

  True skill statistic, `sens + spec - 1`.

Values are rounded to two decimals, except `TSS`, which is computed from
the rounded sensitivity and specificity.

## Examples

``` r
# \donttest{
# Needs the packages listed in 'Suggests' (tidymodels, tidysdm, Metrics, gt).
# Not run by default: it fits a model.
if (requireNamespace("tidymodels", quietly = TRUE) &&
    requireNamespace("tidysdm", quietly = TRUE) &&
    requireNamespace("Metrics", quietly = TRUE) &&
    requireNamespace("gt", quietly = TRUE)) {
  library(tidymodels)
  train <- sf::st_drop_geometry(ae_aegypti_2017_2024_train)
  test  <- sf::st_drop_geometry(ae_aegypti_2017_2024_test)

  wf <- workflow() |>
    add_recipe(recipe(class ~ ., data = train)) |>
    add_model(logistic_reg() |> set_engine("glm")) |>
    fit(data = train)

  # metrics as a tibble
  metrics_class(test = test, ml = wf, train = train,
                ml_title = "Logistic regression", metrics_data = TRUE)
  # metrics as a formatted table
  metrics_class(test = test, ml = wf, train = train,
                ml_title = "Logistic regression", metrics_data = FALSE)
}
#> ── Attaching packages ────────────────────────────────────── tidymodels 1.5.0 ──
#> ✔ broom        1.0.13     ✔ recipes      1.4.0 
#> ✔ dials        1.4.4      ✔ rsample      1.3.2 
#> ✔ dplyr        1.2.1      ✔ tailor       0.1.0 
#> ✔ ggplot2      4.0.3      ✔ tidyr        1.3.2 
#> ✔ infer        1.1.0      ✔ tune         2.1.0 
#> ✔ modeldata    1.6.0      ✔ workflows    1.3.0 
#> ✔ parsnip      1.6.0      ✔ workflowsets 1.1.1 
#> ✔ purrr        1.2.2      ✔ yardstick    1.4.0 
#> Warning: package ‘dials’ was built under R version 4.6.1
#> Warning: package ‘modeldata’ was built under R version 4.6.1
#> Warning: package ‘recipes’ was built under R version 4.6.1
#> ── Conflicts ───────────────────────────────────────── tidymodels_conflicts() ──
#> ✖ purrr::discard() masks scales::discard()
#> ✖ dplyr::filter()  masks stats::filter()
#> ✖ dplyr::lag()     masks stats::lag()
#> ✖ recipes::step()  masks stats::step()


  


Logistic regression
```
