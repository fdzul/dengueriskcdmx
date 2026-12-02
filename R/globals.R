# Column names used in dplyr/yardstick expressions (avoid "no visible binding" NOTEs)
utils::globalVariables(c(".metric", ".pred_class", ".pred_presence", ".pred_pseudoabs",
                         ".estimate", "Real", "train", "test", "difference", ".data"))
