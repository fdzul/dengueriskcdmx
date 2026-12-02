# Aedes aegypti machine-learning workflow

This page links to the complete workflow used to model the probability
of presence of *Aedes aegypti* in the Metropolitan Area of Mexico City
(2017–2024): exploratory analysis, preprocessing, twelve algorithms with
and without class balancing, hyperparameter tuning by Bayesian
optimisation, and evaluation on the test partition and on the 2025
external data.

## Read the workflow

[**Open the workflow
(HTML)**](https://fdzul.github.io/dengueriskcdmx/workflow_aedes.md) with
all the code, folded, and the results of the three consensus algorithms.

Only **random forest, LightGBM and XGBoost**, the three algorithms whose
mean is the *Ae. aegypti* probability surface of the risk map, are
executed in the HTML. For them, the hyperparameters are the final values
selected by Bayesian optimisation in the primary scenario, and the
tuning code is shown but not run. The other nine algorithms and the
tuning take hours and are shown as code only. The HTML also includes the
consensus of the three algorithms, a Taylor diagram built with
[`taylor_stats()`](https://fdzul.github.io/dengueriskcdmx/reference/taylor_stats.md)
and
[`plot_taylor()`](https://fdzul.github.io/dengueriskcdmx/reference/plot_taylor.md),
and the risk-map surface.

## Run it yourself

Download the Quarto file:
[`ml_code_aedes.qmd`](https://github.com/fdzul/dengueriskcdmx/blob/main/workflow/ml_code_aedes.qmd).
It uses the data and functions of this package
(`ae_aegypti_2017_2024_train`, `ae_aegypti_2017_2024_test`,
`ae_aegypti_2025`,
[`metrics_class()`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)),
so no other file is needed. To run all the algorithms and the tuning,
set `eval: true` in the header of the file.

\
[`install.packages`](https://rdrr.io/r/utils/install.packages.html)`(``"dengueriskcdmx"``, repos ``=`` ``"https://fdzul.r-universe.dev"``)`\
`quarto``::`[`quarto_render`](https://quarto-dev.github.io/quarto-r/reference/quarto_render.html)`(``"ml_code_aedes.qmd"``)`

## Related functions

[`metrics_class()`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md),
[`topsis_rank()`](https://fdzul.github.io/dengueriskcdmx/reference/topsis_rank.md),
[`plot_topsis()`](https://fdzul.github.io/dengueriskcdmx/reference/plot_topsis.md),
[`taylor_stats()`](https://fdzul.github.io/dengueriskcdmx/reference/taylor_stats.md)
and
[`plot_taylor()`](https://fdzul.github.io/dengueriskcdmx/reference/plot_taylor.md):
see the
[reference](https://fdzul.github.io/dengueriskcdmx/reference/index.md).
