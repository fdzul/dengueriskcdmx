# Taylor diagram

Draws a Taylor diagram from the output of
[`taylor_stats()`](https://fdzul.github.io/dengueriskcdmx/reference/taylor_stats.md).
The reference is the black diamond at (1, 0). The distance from the
origin is the standard deviation (normalised by that of the reference),
the angle is the correlation, and the dashed arcs around the reference
are the centred RMS difference.

## Usage

``` r
plot_taylor(stats, rmax = NULL, palette = NULL)
```

## Arguments

- stats:

  The output of
  [`taylor_stats()`](https://fdzul.github.io/dengueriskcdmx/reference/taylor_stats.md).

- rmax:

  Maximum radius of the diagram. If `NULL`, it is chosen from the data.

- palette:

  Optional named vector of colours, one per model.

## Value

A `ggplot` object.

## See also

[`taylor_stats()`](https://fdzul.github.io/dengueriskcdmx/reference/taylor_stats.md)

## Examples

``` r
if (requireNamespace("ggplot2", quietly = TRUE)) {
  set.seed(1)
  obs <- rbinom(300, 1, 0.3)
  d <- data.frame(
    model = rep(c("A", "B"), each = 300),
    obs   = rep(obs, 2),
    pred  = c(plogis(2 * obs - 1 + rnorm(300)), plogis(0.5 * obs + rnorm(300)))
  )
  plot_taylor(taylor_stats(d))
}
```
