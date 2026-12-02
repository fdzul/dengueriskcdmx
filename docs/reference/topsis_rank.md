# Multi-criteria ranking of alternatives with TOPSIS

Ranks a set of alternatives (for example, machine-learning algorithms)
with the TOPSIS method (Technique for Order of Preference by Similarity
to Ideal Solution). The ranking is **descriptive**: it summarises
several criteria in one score, but it is not a statistical test and it
is not used in the package to select models.

## Usage

``` r
topsis_rank(
  data,
  criteria,
  benefit,
  weights = NULL,
  id = NULL,
  n_sim = 0,
  seed = 1
)
```

## Arguments

- data:

  A data frame with one row per alternative and one column per
  criterion.

- criteria:

  Character vector with the names of the criterion columns.

- benefit:

  Logical vector, one value per criterion: `TRUE` if a higher value is
  better (for example, AUC or TSS) and `FALSE` if a lower value is
  better (for example, the difference between the cross-validated and
  the external TSS).

- weights:

  Numeric vector of weights, one per criterion. If `NULL` (default), all
  criteria have the same weight. Weights are rescaled to add up to 1.

- id:

  Optional name of a column that identifies each alternative. Only used
  to report the alternatives excluded for missing values.

- n_sim:

  Number of random weight vectors used to assess how robust the ranking
  is to the choice of weights. `0` (default) skips this step.

- seed:

  Seed of the random weights (used only if `n_sim > 0`).

## Value

A data frame with the columns of `data` for the alternatives kept,
sorted from best to worst, plus `closeness` (the TOPSIS score) and
`rank`. If `n_sim > 0` it also has `p_top3` and `p_rank1`. The attribute
`excluded` lists the alternatives excluded (row numbers, or the values
of `id`).

## Details

The decision matrix is normalised by the Euclidean norm of each column,
multiplied by the weights, and the distances to the ideal solution (best
value of every criterion, \\(D^+\\)) and to the anti-ideal solution
(worst value, \\(D^-\\)) are computed. The score of each alternative is
its closeness to the ideal solution, \\(C = D^- / (D^+ + D^-)\\),
between 0 (worst) and 1 (best).

Alternatives with a missing or non-finite value in any criterion are
excluded.

If `n_sim > 0`, the ranking is recomputed with `n_sim` weight vectors
drawn from a uniform Dirichlet distribution, and the proportion of draws
in which each alternative is first (`p_rank1`) or among the first three
(`p_top3`) is returned.

## See also

[`plot_topsis()`](https://fdzul.github.io/dengueriskcdmx/reference/plot_topsis.md)

## Examples

``` r
# Illustrative values (not results of the package)
x <- data.frame(
  model     = c("A", "B", "C", "D"),
  tss       = c(0.80, 0.75, 0.60, 0.70),
  auc       = c(0.95, 0.93, 0.85, 0.90),
  gap       = c(0.02, 0.05, 0.20, 0.10)   # |TSS cross-validated - TSS external|
)
topsis_rank(x, criteria = c("tss", "auc", "gap"),
            benefit = c(TRUE, TRUE, FALSE), id = "model")
#>   model  tss  auc  gap closeness rank
#> 1     A 0.80 0.95 0.02 1.0000000    1
#> 2     B 0.75 0.93 0.05 0.8301221    2
#> 3     D 0.70 0.90 0.10 0.5535625    3
#> 4     C 0.60 0.85 0.20 0.0000000    4

# Robustness to the weights
topsis_rank(x, c("tss", "auc", "gap"), c(TRUE, TRUE, FALSE),
            id = "model", n_sim = 1000)
#>   model  tss  auc  gap closeness rank p_top3 p_rank1
#> 1     A 0.80 0.95 0.02 1.0000000    1      1       1
#> 2     B 0.75 0.93 0.05 0.8301221    2      1       0
#> 3     D 0.70 0.90 0.10 0.5535625    3      1       0
#> 4     C 0.60 0.85 0.20 0.0000000    4      0       0
```
