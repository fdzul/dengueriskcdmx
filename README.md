# dengueriskcdmx <img src="man/figures/logo.png" align="right" height="260" alt="dengueriskcdmx hexagon logo" />

<!-- badges: start -->
[![R-universe](https://fdzul.r-universe.dev/badges/dengueriskcdmx)](https://fdzul.r-universe.dev/dengueriskcdmx)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://fdzul.github.io/dengueriskcdmx/LICENSE.html)
[![Lifecycle: experimental](https://img.shields.io/badge/lifecycle-experimental-orange.svg)](https://lifecycle.r-lib.org/articles/stages.html#experimental)
[![Python version](https://img.shields.io/badge/Python%20version-dengueriskcdmx--py-3776AB?logo=python&logoColor=white)](https://fdzul.github.io/dengueriskcdmx-py/)
[![Docs](https://img.shields.io/badge/docs-pkgdown-1f4e79)](https://fdzul.github.io/dengueriskcdmx/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24739599.svg)](https://doi.org/10.5281/zenodo.24739599)
<!-- badges: end -->

Data, rasters and code for supporting the **Risk Map of Dengue Transmission in the Metropolitan Area of Mexico City**.

dengueriskcdmx is part of the [dengueverse](https://fdzul.github.io/dengueverse/), a set of R and Python packages for the analysis of dengue transmission in Mexico.

## Installation

```r
# install.packages("remotes")
remotes::install_github("fdzul/dengueriskcdmx")
```

## What is included

| Object | Description |
|---|---|
| `ae_aegypti_2017_2024` | *Ae. aegypti* ovitrap presences and pseudo-absences, 2017-2024, with the `split` column (train / test) |
| `ae_aegypti_2017_2024_train` | Training partition (80%) |
| `ae_aegypti_2017_2024_test` | Test partition (20%) |
| `ae_aegypti_2025` | External validation data, 2025 |
| `aoi` | Study area (Mexico City Metropolitan Area) |

Each data set has the class (`presence` / `pseudoabs`), nine predictors (`built`, `tree`, `ndvi`, `prcp`, `ia`, `ice`, `im`, `pop`, `hfp`) and the point geometry. The partition is 80/20, stratified by class, with seed 12345.

The code of the *Ae. aegypti* machine-learning workflow (`ml_code_aedes.qmd`) is available as an article on the [package website](https://fdzul.github.io/dengueriskcdmx/).

Three rasters (about 500 m) are shipped in `inst/extdata`, all derived from the consensus (mean of the probabilities) of Random Forest, LightGBM and XGBoost models:

| `layer` | Raster |
|---|---|
| `"aedes"` | Probability of *Ae. aegypti* occurrence |
| `"dengue"` | Probability of confirmed imported dengue cases |
| `"risk"` | Five-level epidemiological risk |

## Example

```r
library(dengueriskcdmx)

# ovitrap data
table(ae_aegypti_2017_2024$class)

# rasters (requires the terra package)
r <- ae_raster("aedes")
terra::plot(r)
```

## Data availability

The ovitrap data are included. The data on confirmed dengue cases used to fit the case model are **not** published; only the derived probability and risk rasters are provided.

## Dashboard

An interactive version of the maps is available at <https://eclectic-alfajores-088839.netlify.app/>.

## Citation

Software: please cite the Zenodo DOI, [10.5281/zenodo.24739599](https://doi.org/10.5281/zenodo.24739599) (all versions).

Article: Dzul Manzanilla FA, Correa-Morales F, Huerta H, Mejía-Guevara MD, Gómez-Dantés H, Dávalos Becerril E. Risk Map of Dengue Transmission in the Metropolitan Area of Mexico City (under review).

## License

MIT
