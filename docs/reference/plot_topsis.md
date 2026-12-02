# Bar plot of a TOPSIS ranking

Horizontal bars, sorted by the TOPSIS score, with the score as label.

## Usage

``` r
plot_topsis(x, label = NULL, palette = NULL)
```

## Arguments

- x:

  The output of
  [`topsis_rank()`](https://fdzul.github.io/dengueriskcdmx/reference/topsis_rank.md).

- label:

  Name of the column with the names of the alternatives. If `NULL`, the
  first character or factor column is used.

- palette:

  Optional named vector of colours, one per alternative.

## Value

A `ggplot` object.

## See also

[`topsis_rank()`](https://fdzul.github.io/dengueriskcdmx/reference/topsis_rank.md)

## Examples

``` r
if (requireNamespace("ggplot2", quietly = TRUE)) {
  x <- data.frame(model = c("A", "B", "C", "D"),
                  tss = c(0.80, 0.75, 0.60, 0.70),
                  auc = c(0.95, 0.93, 0.85, 0.90),
                  gap = c(0.02, 0.05, 0.20, 0.10))
  plot_topsis(topsis_rank(x, c("tss", "auc", "gap"), c(TRUE, TRUE, FALSE)))
}
```
