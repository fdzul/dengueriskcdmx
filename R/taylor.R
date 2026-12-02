#' Statistics for a Taylor diagram
#'
#' For each model, computes the statistics needed to place it in a Taylor
#' diagram: the correlation with the reference, the standard deviation of the
#' predictions and of the reference, the standard deviation normalised by that of
#' the reference, and the centred root-mean-square difference (also normalised).
#' The diagram is **descriptive**: it shows how close the predictions of each
#' model are to the reference, and it is not used in the package to select
#' models.
#'
#' @param data A data frame with one row per model and cell (or point).
#' @param model Name of the column that identifies the model.
#' @param obs Name of the column with the reference: the observed class coded
#'   0/1, or a continuous reference such as the consensus of other models.
#' @param pred Name of the column with the prediction (probability).
#'
#' @return A data frame with one row per model and the columns `model`, `r`
#'   (correlation), `sd_pred`, `sd_obs`, `sd_norm` (`sd_pred / sd_obs`) and
#'   `crmse_norm` (centred RMS difference divided by `sd_obs`).
#'
#' @details With a 0/1 reference the diagram measures how well the continuous
#'   prediction follows the observed class. With a continuous reference (for
#'   example, the mean of the other models) it measures the agreement among
#'   models cell by cell, not their accuracy.
#'
#' @examples
#' # Simulated data, for illustration only
#' set.seed(1)
#' obs <- rbinom(300, 1, 0.3)
#' d <- data.frame(
#'   model = rep(c("A", "B"), each = 300),
#'   obs   = rep(obs, 2),
#'   pred  = c(plogis(2 * obs - 1 + rnorm(300)), plogis(0.5 * obs + rnorm(300)))
#' )
#' taylor_stats(d)
#'
#' @seealso [plot_taylor()]
#' @export
taylor_stats <- function(data, model = "model", obs = "obs", pred = "pred") {
    if (!all(c(model, obs, pred) %in% names(data))) {
        stop("`model`, `obs` and `pred` must be columns of `data`.")
    }
    parts <- split(data, data[[model]])
    res <- lapply(names(parts), function(m) {
        d <- parts[[m]]
        d <- d[is.finite(d[[pred]]) & is.finite(d[[obs]]), , drop = FALSE]
        r <- suppressWarnings(stats::cor(d[[pred]], d[[obs]]))
        sdp <- stats::sd(d[[pred]])
        sdo <- stats::sd(d[[obs]])
        data.frame(model = m, r = r, sd_pred = sdp, sd_obs = sdo,
                   sd_norm = sdp / sdo, stringsAsFactors = FALSE)
    })
    out <- do.call(rbind, res)
    out$crmse_norm <- sqrt(pmax(1 + out$sd_norm^2 - 2 * out$sd_norm * out$r, 0))
    rownames(out) <- NULL
    out
}

#' Taylor diagram
#'
#' Draws a Taylor diagram from the output of [taylor_stats()]. The reference is
#' the black diamond at (1, 0). The distance from the origin is the standard
#' deviation (normalised by that of the reference), the angle is the
#' correlation, and the dashed arcs around the reference are the centred RMS
#' difference.
#'
#' @param stats The output of [taylor_stats()].
#' @param rmax Maximum radius of the diagram. If `NULL`, it is chosen from the
#'   data.
#' @param palette Optional named vector of colours, one per model.
#'
#' @return A `ggplot` object.
#'
#' @examples
#' if (requireNamespace("ggplot2", quietly = TRUE)) {
#'   set.seed(1)
#'   obs <- rbinom(300, 1, 0.3)
#'   d <- data.frame(
#'     model = rep(c("A", "B"), each = 300),
#'     obs   = rep(obs, 2),
#'     pred  = c(plogis(2 * obs - 1 + rnorm(300)), plogis(0.5 * obs + rnorm(300)))
#'   )
#'   plot_taylor(taylor_stats(d))
#' }
#' @seealso [taylor_stats()]
#' @export
plot_taylor <- function(stats, rmax = NULL, palette = NULL) {
    if (!requireNamespace("ggplot2", quietly = TRUE)) {
        stop("Package 'ggplot2' is needed for this function.")
    }
    st <- stats[is.finite(stats$r) & is.finite(stats$sd_norm), , drop = FALSE]
    if (nrow(st) == 0) stop("No model with finite statistics.")
    if (is.null(rmax)) rmax <- max(1.25, ceiling(max(st$sd_norm) * 10) / 10 + 0.1)

    th <- seq(0, pi / 2, length.out = 200)
    circ <- do.call(rbind, lapply(seq(0.25, rmax, 0.25), function(rr) {
        data.frame(x = rr * cos(th), y = rr * sin(th), rr = rr)
    }))
    rms <- do.call(rbind, lapply(seq(0.25, 1.5, 0.25), function(rr) {
        a <- seq(0, pi, length.out = 300)
        x <- 1 + rr * cos(a)
        y <- rr * sin(a)
        k <- sqrt(x^2 + y^2) <= rmax & y >= 0 & x >= 0
        data.frame(x = x[k], y = y[k], rr = rr)
    }))
    cb <- c(0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .99, 1)
    rays <- data.frame(r = cb, x = rmax * cb, y = rmax * sqrt(1 - cb^2))
    st$x <- st$sd_norm * st$r
    st$y <- st$sd_norm * sqrt(1 - pmin(st$r^2, 1))

    p <- ggplot2::ggplot() +
        ggplot2::geom_path(data = rms, ggplot2::aes(.data$x, .data$y, group = .data$rr),
                           colour = "#2a9d8f", linetype = "dashed", linewidth = 0.4) +
        ggplot2::geom_path(data = circ, ggplot2::aes(.data$x, .data$y, group = .data$rr),
                           colour = "grey70", linewidth = 0.3) +
        ggplot2::geom_segment(data = rays,
                              ggplot2::aes(x = 0, y = 0, xend = .data$x, yend = .data$y),
                              colour = "grey80", linewidth = 0.3) +
        ggplot2::geom_text(data = rays,
                           ggplot2::aes(.data$x * 1.04, .data$y * 1.04, label = .data$r),
                           size = 3, colour = "grey30") +
        ggplot2::geom_point(ggplot2::aes(x = 1, y = 0), shape = 18, size = 5,
                            colour = "black") +
        ggplot2::geom_point(data = st,
                            ggplot2::aes(.data$x, .data$y, colour = .data$model),
                            size = 3.8) +
        ggplot2::geom_text(data = st,
                           ggplot2::aes(.data$x, .data$y, label = .data$model,
                                        colour = .data$model),
                           size = 3.2, vjust = -1, show.legend = FALSE) +
        ggplot2::coord_fixed(xlim = c(0, rmax * 1.08), ylim = c(0, rmax * 1.08),
                             expand = FALSE, clip = "off") +
        ggplot2::labs(x = "Standard deviation (normalised by the reference)",
                      y = "Standard deviation (normalised by the reference)") +
        ggplot2::theme_minimal(base_size = 12) +
        ggplot2::theme(panel.grid = ggplot2::element_blank(),
                       legend.position = "none",
                       axis.title = ggplot2::element_text(face = "bold"),
                       plot.margin = ggplot2::margin(12, 24, 12, 12))
    if (!is.null(palette)) p <- p + ggplot2::scale_colour_manual(values = palette)
    p
}
