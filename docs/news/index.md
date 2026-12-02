# Changelog

## dengueriskcdmx 0.1.0

- First release.
- Data: *Aedes aegypti* ovitrap presences and pseudo-absences
  (2017-2024, with training and test partitions), external validation
  data (2025) and the study area (`aoi`).
- Rasters in `inst/extdata`: probability of *Ae. aegypti* occurrence,
  probability of confirmed imported dengue cases and the five-level
  epidemiological risk map.
- [`metrics_class()`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md):
  internal performance metrics (confusion matrix, AUC, Boyce index,
  Brier score, AUC PR and TSS) of a fitted classifier.
- Vignettes with the machine-learning workflow and the risk maps.
