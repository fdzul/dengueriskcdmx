#' Multi-criteria ranking of alternatives with TOPSIS
#'
#' Ranks a set of alternatives (for example, machine-learning algorithms) with
#' the TOPSIS method (Technique for Order of Preference by Similarity to Ideal
#' Solution). The ranking is **descriptive**: it summarises several criteria in
#' one score, but it is not a statistical test and it is not used in the package
#' to select models.
#'
#' @param data A data frame with one row per alternative and one column per
#'   criterion.
#' @param criteria Character vector with the names of the criterion columns.
#' @param benefit Logical vector, one value per criterion: `TRUE` if a higher
#'   value is better (for example, AUC or TSS) and `FALSE` if a lower value is
#'   better (for example, the difference between the cross-validated and the
#'   external TSS).
#' @param weights Numeric vector of weights, one per criterion. If `NULL`
#'   (default), all criteria have the same weight. Weights are rescaled to add
#'   up to 1.
#' @param id Optional name of a column that identifies each alternative. Only
#'   used to report the alternatives excluded for missing values.
#' @param n_sim Number of random weight vectors used to assess how robust the
#'   ranking is to the choice of weights. `0` (default) skips this step.
#' @param seed Seed of the random weights (used only if `n_sim > 0`).
#'
#' @details
#' The decision matrix is normalised by the Euclidean norm of each column,
#' multiplied by the weights, and the distances to the ideal solution (best value
#' of every criterion, \eqn{D^+}) and to the anti-ideal solution (worst value,
#' \eqn{D^-}) are computed. The score of each alternative is its closeness to the
#' ideal solution, \eqn{C = D^- / (D^+ + D^-)}, between 0 (worst) and 1 (best).
#'
#' Alternatives with a missing or non-finite value in any criterion are excluded.
#'
#' If `n_sim > 0`, the ranking is recomputed with `n_sim` weight vectors drawn
#' from a uniform Dirichlet distribution, and the proportion of draws in which
#' each alternative is first (`p_rank1`) or among the first three (`p_top3`) is
#' returned.
#'
#' @return A data frame with the columns of `data` for the alternatives kept,
#'   sorted from best to worst, plus `closeness` (the TOPSIS score) and `rank`.
#'   If `n_sim > 0` it also has `p_top3` and `p_rank1`. The attribute `excluded`
#'   lists the alternatives excluded (row numbers, or the values of `id`).
#'
#' @examples
#' # Illustrative values (not results of the package)
#' x <- data.frame(
#'   model     = c("A", "B", "C", "D"),
#'   tss       = c(0.80, 0.75, 0.60, 0.70),
#'   auc       = c(0.95, 0.93, 0.85, 0.90),
#'   gap       = c(0.02, 0.05, 0.20, 0.10)   # |TSS cross-validated - TSS external|
#' )
#' topsis_rank(x, criteria = c("tss", "auc", "gap"),
#'             benefit = c(TRUE, TRUE, FALSE), id = "model")
#'
#' # Robustness to the weights
#' topsis_rank(x, c("tss", "auc", "gap"), c(TRUE, TRUE, FALSE),
#'             id = "model", n_sim = 1000)
#'
#' @seealso [plot_topsis()]
#' @export
topsis_rank <- function(data, criteria, benefit, weights = NULL, id = NULL,
                        n_sim = 0, seed = 1) {
    if (!is.data.frame(data)) stop("`data` must be a data frame.")
    if (!all(criteria %in% names(data))) {
        stop("Some `criteria` are not columns of `data`.")
    }
    if (length(benefit) != length(criteria)) {
        stop("`benefit` must have one value per criterion.")
    }
    k <- length(criteria)
    w <- if (is.null(weights)) rep(1 / k, k) else weights / sum(weights)
    if (length(w) != k) stop("`weights` must have one value per criterion.")

    M <- as.matrix(data[criteria])
    storage.mode(M) <- "double"
    keep <- apply(M, 1, function(z) all(is.finite(z)))
    if (sum(keep) < 2) stop("At least two alternatives with complete criteria are needed.")

    out <- data[keep, , drop = FALSE]
    out$closeness <- .topsis_closeness(M[keep, , drop = FALSE], w, benefit)
    out$rank <- rank(-out$closeness, ties.method = "min")

    if (n_sim > 0) {
        set.seed(seed)
        R <- replicate(n_sim, {
            wr <- stats::rgamma(k, 1)
            wr <- wr / sum(wr)
            rank(-.topsis_closeness(M[keep, , drop = FALSE], wr, benefit))
        })
        out$p_top3  <- rowMeans(R <= 3)
        out$p_rank1 <- rowMeans(R == 1)
    }

    out <- out[order(-out$closeness), , drop = FALSE]
    rownames(out) <- NULL
    attr(out, "excluded") <- if (!is.null(id) && id %in% names(data)) {
        as.character(data[[id]][!keep])
    } else {
        which(!keep)
    }
    out
}

# Closeness to the ideal solution (internal)
.topsis_closeness <- function(M, w, benefit) {
    nrm <- sqrt(colSums(M^2))
    nrm[nrm == 0] <- 1
    V <- sweep(sweep(M, 2, nrm, "/"), 2, w, "*")
    best  <- ifelse(benefit, apply(V, 2, max), apply(V, 2, min))
    worst <- ifelse(benefit, apply(V, 2, min), apply(V, 2, max))
    dp <- sqrt(rowSums(sweep(V, 2, best)^2))
    dm <- sqrt(rowSums(sweep(V, 2, worst)^2))
    dm / (dp + dm)
}

#' Bar plot of a TOPSIS ranking
#'
#' Horizontal bars, sorted by the TOPSIS score, with the score as label.
#'
#' @param x The output of [topsis_rank()].
#' @param label Name of the column with the names of the alternatives. If
#'   `NULL`, the first character or factor column is used.
#' @param palette Optional named vector of colours, one per alternative.
#'
#' @return A `ggplot` object.
#'
#' @examples
#' if (requireNamespace("ggplot2", quietly = TRUE)) {
#'   x <- data.frame(model = c("A", "B", "C", "D"),
#'                   tss = c(0.80, 0.75, 0.60, 0.70),
#'                   auc = c(0.95, 0.93, 0.85, 0.90),
#'                   gap = c(0.02, 0.05, 0.20, 0.10))
#'   plot_topsis(topsis_rank(x, c("tss", "auc", "gap"), c(TRUE, TRUE, FALSE)))
#' }
#' @seealso [topsis_rank()]
#' @export
plot_topsis <- function(x, label = NULL, palette = NULL) {
    if (!requireNamespace("ggplot2", quietly = TRUE)) {
        stop("Package 'ggplot2' is needed for this function.")
    }
    if (is.null(label)) {
        cand <- names(x)[vapply(x, function(z) is.character(z) || is.factor(z), logical(1))]
        if (length(cand) == 0) stop("Cannot find the column with the names; use `label`.")
        label <- cand[1]
    }
    x$alt <- factor(as.character(x[[label]]),
                    levels = as.character(x[[label]])[order(x$closeness)])
    p <- ggplot2::ggplot(x, ggplot2::aes(x = .data$closeness, y = .data$alt,
                                         fill = .data$alt)) +
        ggplot2::geom_col(width = 0.75) +
        ggplot2::geom_text(ggplot2::aes(label = sprintf("%.2f", .data$closeness)),
                           hjust = -0.1, size = 3.4) +
        ggplot2::scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2),
                                    expand = ggplot2::expansion(mult = c(0, 0.08))) +
        ggplot2::labs(x = "Performance score (TOPSIS closeness)", y = NULL) +
        ggplot2::theme_minimal(base_size = 12) +
        ggplot2::theme(legend.position = "none",
                       axis.title = ggplot2::element_text(face = "bold"))
    if (!is.null(palette)) p <- p + ggplot2::scale_fill_manual(values = palette)
    p
}
