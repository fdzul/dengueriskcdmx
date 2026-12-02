## Submission

This is a new submission.

The package distributes the data, rasters and functions behind the dengue transmission risk map of the Metropolitan Area of Mexico City: ovitrap presence/pseudo-absence data of *Aedes aegypti* (training, test and external-validation sets), the study-area polygon, three probability/risk rasters in `inst/extdata`, and functions to evaluate and compare classification models (`metrics_class()`, `topsis_rank()`, `plot_topsis()`, `taylor_stats()`, `plot_taylor()`).

## Test environments

* local macOS (aarch64), R 4.6.0
* Windows (win-builder), R-devel (2026-11-17 r90926 ucrt)

## R CMD check results

0 errors | 0 warnings | 1 note

* checking CRAN incoming feasibility ... NOTE
  * "New submission".
  * "Possibly misspelled words in DESCRIPTION": *Aedes*, *aegypti* (genus and species of the mosquito), *ovitrap* (a standard mosquito egg-trap) and *sociodemographic*. All are spelled correctly.
  * "Suggests or Enhances not in mainstream repositories: rgeomex". `rgeomex` (administrative boundaries of Mexico) is not on CRAN. It is in `Suggests` and `Additional_repositories` points to https://fdzul.r-universe.dev, where it is available. It is used only in the interactive-map articles of the package website, which are not part of the built package. The package code, examples and vignette do not need it.

On the local macOS check, a warning that the `sf` package was built under a newer R version comes from the local installation and not from this package; it does not appear on win-builder.

## Notes for the reviewer

* The long, interactive articles (maps and the full machine-learning workflow) are built only for the package website (`vignettes/articles`, excluded with `.Rbuildignore`), so the source package stays small (about 1.2 MB). The one vignette in the package is light and runs in a few seconds.
* The ovitrap records come from the Mexico City health services' surveillance network. The data are distributed with the authorization of the data owner (CENAPRECE).
* Examples that fit models are wrapped in `\donttest{}`.

## Downstream dependencies

There are none (new package).
