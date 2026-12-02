# Introduction to dengueriskcdmx

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`dengueriskcdmx`](https://github.com/fdzul/dengueriskcdmx)`)`\
`#> Loading required package: sf`\
`#> Warning: package 'sf' was built under R version 4.6.1`\
`#> Linking to GEOS 3.13.0, GDAL 3.8.5, PROJ 9.5.1; sf_use_s2() is TRUE`

`dengueriskcdmx` contains the prediction surfaces and the data behind
the dengue risk map of the Metropolitan Area of Mexico City, plus a few
functions to evaluate and compare classification models. This vignette
is deliberately light. The interactive maps and the full modelling
workflow are available as articles on the package website:
<https://fdzul.github.io/dengueriskcdmx/>.

## Prediction surfaces

[`ae_raster()`](https://fdzul.github.io/dengueriskcdmx/reference/ae_raster.md)
reads the surfaces shipped with the package as `SpatRaster` objects: the
probability of *Aedes aegypti* presence (`"aedes"`), the probability of
dengue transmission (`"dengue"`) and the epidemiological risk
(`"risk"`).

\
`aedes`` ``<-`` `[`ae_raster`](https://fdzul.github.io/dengueriskcdmx/reference/ae_raster.md)`(``"aedes"``)`\
`terra``::`[`plot`](https://rspatial.github.io/terra/reference/plot.html)`(``aedes``, main ``=`` ``"Probability of Aedes aegypti presence"``)`

![](introduction_files/figure-html/aedes-1.png)

\
`dengue`` ``<-`` `[`ae_raster`](https://fdzul.github.io/dengueriskcdmx/reference/ae_raster.md)`(``"dengue"``)`\
`terra``::`[`plot`](https://rspatial.github.io/terra/reference/plot.html)`(``dengue``, main ``=`` ``"Probability of dengue transmission"``)`

![](introduction_files/figure-html/dengue-1.png)

## Data

The ovitrap data used to fit the *Aedes aegypti* models, with the
training and test split, are included:

\
[`dim`](https://rdrr.io/r/base/dim.html)`(``ae_aegypti_2017_2024_train``)`\
`#> [1] 1052   11`\
[`dim`](https://rdrr.io/r/base/dim.html)`(``ae_aegypti_2017_2024_test``)`\
`#> [1] 263  11`

## Evaluating and comparing models

[`metrics_class()`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)
computes classification metrics of a fitted workflow on the training and
test sets.
[`topsis_rank()`](https://fdzul.github.io/dengueriskcdmx/reference/topsis_rank.md)
and
[`taylor_stats()`](https://fdzul.github.io/dengueriskcdmx/reference/taylor_stats.md)
summarise several models in one score or in a Taylor diagram. Both are
**descriptive** tools, not selection criteria. Illustrative values:

\
`x`` ``<-`` `[`data.frame`](https://rdrr.io/r/base/data.frame.html)`(`\
`  model ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"A"``, ``"B"``, ``"C"``, ``"D"``)``,`\
`  tss   ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``0.80``, ``0.75``, ``0.60``, ``0.70``)``,`\
`  auc   ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``0.95``, ``0.93``, ``0.85``, ``0.90``)``,`\
`  gap   ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``0.02``, ``0.05``, ``0.20``, ``0.10``)`\
`)`\
[`topsis_rank`](https://fdzul.github.io/dengueriskcdmx/reference/topsis_rank.md)`(``x``, criteria ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"tss"``, ``"auc"``, ``"gap"``)``,`\
`            benefit ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``TRUE``, ``TRUE``, ``FALSE``)``, id ``=`` ``"model"``)`\
`#>   model  tss  auc  gap closeness rank`\
`#> 1     A 0.80 0.95 0.02 1.0000000    1`\
`#> 2     B 0.75 0.93 0.05 0.8301221    2`\
`#> 3     D 0.70 0.90 0.10 0.5535625    3`\
`#> 4     C 0.60 0.85 0.20 0.0000000    4`

See
[`?metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md),
[`?topsis_rank`](https://fdzul.github.io/dengueriskcdmx/reference/topsis_rank.md),
[`?plot_topsis`](https://fdzul.github.io/dengueriskcdmx/reference/plot_topsis.md),
[`?taylor_stats`](https://fdzul.github.io/dengueriskcdmx/reference/taylor_stats.md)
and
[`?plot_taylor`](https://fdzul.github.io/dengueriskcdmx/reference/plot_taylor.md)
for details and examples.
