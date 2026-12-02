# Statistics for a Taylor diagram

For each model, computes the statistics needed to place it in a Taylor
diagram: the correlation with the reference, the standard deviation of
the predictions and of the reference, the standard deviation normalised
by that of the reference, and the centred root-mean-square difference
(also normalised). The diagram is **descriptive**: it shows how close
the predictions of each model are to the reference, and it is not used
in the package to select models.

## Usage

``` r
taylor_stats(data, model = "model", obs = "obs", pred = "pred")
```

## Arguments

- data:

  A data frame with one row per model and cell (or point).

- model:

  Name of the column that identifies the model.

- obs:

  Name of the column with the reference: the observed class coded 0/1,
  or a continuous reference such as the consensus of other models.

- pred:

  Name of the column with the prediction (probability).

## Value

A data frame with one row per model and the columns `model`, `r`
(correlation), `sd_pred`, `sd_obs`, `sd_norm` (`sd_pred / sd_obs`) and
`crmse_norm` (centred RMS difference divided by `sd_obs`).

## Details

With a 0/1 reference the diagram measures how well the continuous
prediction follows the observed class. With a continuous reference (for
example, the mean of the other models) it measures the agreement among
models cell by cell, not their accuracy.

## See also

[`plot_taylor()`](https://fdzul.github.io/dengueriskcdmx/reference/plot_taylor.md)

## Examples

``` r
# Simulated data, for illustration only
set.seed(1)
obs <- rbinom(300, 1, 0.3)
d <- data.frame(
  model = rep(c("A", "B"), each = 300),
  obs   = rep(obs, 2),
  pred  = c(plogis(2 * obs - 1 + rnorm(300)), plogis(0.5 * obs + rnorm(300)))
)
taylor_stats(d)
#>   model         r   sd_pred    sd_obs   sd_norm crmse_norm
#> 1     A 0.6823326 0.2522984 0.4480977 0.5630433  0.7407105
#> 2     B 0.1517677 0.2228142 0.4480977 0.4972446  1.0470534
```
