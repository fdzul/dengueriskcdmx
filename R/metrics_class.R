#' Performance metrics of a presence/pseudo-absence classifier
#'
#' Computes, for a fitted binary classifier of the `tidymodels` family, the
#' metrics of the confusion matrix and of the continuous prediction on the
#' training and on the test partition, and the difference between both
#' (train minus test). It is the function used in the workflow of the package
#' to evaluate each algorithm internally (see the vignettes).
#'
#' @param test Data frame (or `sf` object) with the test partition. It must
#'   contain the outcome `class`, a factor with levels `presence` and
#'   `pseudoabs`, and the predictors used by the model.
#' @param ml A fitted `workflow` (see [workflows::workflow()]), whose
#'   `predict()` method returns the class (`.pred_class`) and the probabilities
#'   (`.pred_presence`, `.pred_pseudoabs`).
#' @param train Data frame (or `sf` object) with the training partition, with
#'   the same columns as `test`.
#' @param ml_title Character. Title of the table when `metrics_data = FALSE`.
#' @param metrics_data Logical. If `TRUE`, the function returns the metrics as
#'   a tibble; if `FALSE`, as a formatted `gt` table with `ml_title` as title.
#'
#' @details
#' The class metrics are those of [yardstick::conf_mat()] summarised with
#' `summary()`: the confusion matrix is built with the predicted class and the
#' observed `class`, taking `presence` as the event. They include, among others,
#' `sens` (sensitivity), `spec` (specificity), `accuracy` and `bal_accuracy`.
#' To these are added:
#' \describe{
#'   \item{`auc`}{Area under the ROC curve ([Metrics::auc()]).}
#'   \item{`BCI`}{Continuous Boyce index ([tidysdm::boyce_cont_vec()]).}
#'   \item{`Brier Score`}{Brier score ([yardstick::brier_class_vec()]).}
#'   \item{`AUC PR`}{Area under the precision-recall curve
#'     ([yardstick::pr_auc_vec()]).}
#'   \item{`TSS`}{True skill statistic, `sens + spec - 1`.}
#' }
#' Values are rounded to two decimals, except `TSS`, which is computed from the
#' rounded sensitivity and specificity.
#'
#' @return If `metrics_data = TRUE`, a tibble with the columns `.metric`,
#'   `.estimator`, `train`, `test` and `difference`. If `metrics_data = FALSE`,
#'   a `gt` table with the same content, with the main metrics in bold.
#'
#' @examples
#' \donttest{
#' # Needs the packages listed in 'Suggests' (tidymodels, tidysdm, Metrics, gt).
#' # Not run by default: it fits a model.
#' if (requireNamespace("tidymodels", quietly = TRUE) &&
#'     requireNamespace("tidysdm", quietly = TRUE) &&
#'     requireNamespace("Metrics", quietly = TRUE) &&
#'     requireNamespace("gt", quietly = TRUE)) {
#'   library(tidymodels)
#'   train <- sf::st_drop_geometry(ae_aegypti_2017_2024_train)
#'   test  <- sf::st_drop_geometry(ae_aegypti_2017_2024_test)
#'
#'   wf <- workflow() |>
#'     add_recipe(recipe(class ~ ., data = train)) |>
#'     add_model(logistic_reg() |> set_engine("glm")) |>
#'     fit(data = train)
#'
#'   # metrics as a tibble
#'   metrics_class(test = test, ml = wf, train = train,
#'                 ml_title = "Logistic regression", metrics_data = TRUE)
#'   # metrics as a formatted table
#'   metrics_class(test = test, ml = wf, train = train,
#'                 ml_title = "Logistic regression", metrics_data = FALSE)
#' }
#' }
#'
#' @export
metrics_class <- function(test, ml, train, ml_title, metrics_data) {
    table <- dplyr::bind_cols(
        stats::predict(ml, new_data = train) |>
            dplyr::mutate(Real = train$class) |>
            yardstick::conf_mat(truth = Real, estimate = .pred_class) |>
            summary() |>
            dplyr::rename(train = .estimate),
        stats::predict(ml, new_data = test) |>
            dplyr::mutate(Real = test$class) |>
            yardstick::conf_mat(truth = Real, estimate = .pred_class) |>
            summary() |>
            dplyr::rename(test = .estimate) |>
            dplyr::select(test)) |>
        dplyr::mutate(difference = train - test) |>
        dplyr::mutate(train = round(train, 2),
                      test = round(test, 2),
                      difference = round(difference, 2))

    tss <- table |>
        dplyr::filter(.metric %in% c("sens", "spec"))

    y <- stats::predict(ml, new_data = train, type = "prob") |>
        dplyr::mutate(Real = train$class) |>
        dplyr::mutate(Real = ifelse(Real == "presence", 1, 0))

    x <- stats::predict(ml, new_data = test, type = "prob") |>
        dplyr::mutate(Real = test$class) |>
        dplyr::mutate(Real = ifelse(Real == "presence", 1, 0)) |>
        dplyr::select(-.pred_pseudoabs)

    y_class <- stats::predict(ml, new_data = train, type = "prob") |>
        dplyr::mutate(Real = train$class)

    x_class <- stats::predict(ml, new_data = test, type = "prob") |>
        dplyr::mutate(Real = test$class) |>
        dplyr::select(-.pred_pseudoabs)

    out <- table |>
        dplyr::bind_rows(
            tibble::tibble(.metric = "auc", .estimator = "binary",
                           train = round(Metrics::auc(y$Real, y$.pred_presence), 2),
                           test = round(Metrics::auc(x$Real, x$.pred_presence), 2),
                           difference = round(train - test, 2)),
            tibble::tibble(.metric = "BCI", .estimator = "binary",
                           train = round(tidysdm::boyce_cont_vec(y_class$Real, y_class$.pred_presence), 2),
                           test = round(tidysdm::boyce_cont_vec(x_class$Real, x_class$.pred_presence), 2),
                           difference = round(train - test, 2)),
            tibble::tibble(.metric = "Brier Score", .estimator = "binary",
                           train = round(yardstick::brier_class_vec(y_class$Real, y_class$.pred_presence), 2),
                           test = round(yardstick::brier_class_vec(x_class$Real, x_class$.pred_presence), 2),
                           difference = round(train - test, 2)),
            tibble::tibble(.metric = "AUC PR", .estimator = "binary",
                           train = round(yardstick::pr_auc_vec(y_class$Real, y_class$.pred_presence), 2),
                           test = round(yardstick::pr_auc_vec(x_class$Real, x_class$.pred_presence), 2),
                           difference = round(train - test, 2)),
            tibble::tibble(.metric = "TSS", .estimator = "binary",
                           train = sum(tss$train) - 1,
                           test = sum(tss$test) - 1,
                           difference = round(train - test, 2)))

    if (isTRUE(metrics_data)) {
        out
    } else {
        out |>
            gt::gt() |>
            gt::tab_header(title = ml_title) |>
            gt::tab_style(
                style = list(gt::cell_text(weight = "bold")),
                locations = gt::cells_body(
                    columns = c(.metric, train, test, difference),
                    rows = .metric %in% c("auc", "TSS", "sens", "AUC PR",
                                          "Brier Score", "accuracy",
                                          "bal_accuracy", "BCI")))
    }
}
