## 1 Objective

Predict the probability of the presence of *Aedes aegypti* in the Mexico
City Metropolitan Area using Machine Learning

NoteWhat is run in this article

All the code of the workflow is shown, but only the parts needed for
**random forest, LightGBM and XGBoost** (the three algorithms whose mean
is the *Ae. aegypti* probability surface of the risk map) are executed.
For these three, the hyperparameters are the final values selected by
Bayesian optimisation in the primary scenario (spatial-block
cross-validation, 2 km buffer, no circular predictors), and the tuning
code is displayed but not run. The other nine algorithms, the versions
with class balancing and the tuning take hours and are shown only as
code. To run everything, download this file and set `eval: true` in the
header. Because the models are refitted, the metrics can differ slightly
from those of the supplementary material (random elements of the
algorithms).

## 2 Load the pkg

Code

``` r
## R
library(tidyverse) 
library(magrittr) 
library(tidymodels) 
library(skimr) 
library(bonsai) 
## Balanceo
library(themis) 
library(parallel)
library(doParallel)
library(discrim)
library(kknn)
library(dengueriskcdmx)   # data, study area and metrics_class()
## External validation data (2025), provided by the package
data_2025 <- dengueriskcdmx::ae_aegypti_2025
```

## 3 Load the dengue dataset and the area of interes

Code

``` r
# Step 1.1 load the dataset ####
# The package data already exclude the circular predictors (temperature,
# minimum temperature and elevation). The `split` column is dropped because the
# 80/20 partition is reproduced below with the same seed.
data <- dengueriskcdmx::ae_aegypti_2017_2024 |>
  dplyr::select(-split)
# Step 1.2 load the area of interes ####
aoi <- dengueriskcdmx::aoi
```

### 3.1 map of the study area and the dataset

Code

``` r
library(mapgl)
maplibre(style = carto_style("positron"),
         zoom = 10,        # Initial zoom level
  minZoom = 5,      # Prevent zooming out too far
  maxZoom = 18,
         bounds = data) |>
    add_circle_layer(id = "dengue",
                     source = data,
                     circle_color = match_expr(
                         column = "class",
                         values = c("presence", "pseudoabs"), # reemplaza por tus valores
                         stops = c("#E01A59", "#0F9D58")),
                     circle_stroke_color = "white", # color = "white"
                     circle_stroke_width = 1, # lwd = 0.5
                     circle_radius = 5) |>
    #    Capa 2 — polígono aoi (sin leyenda)
    add_fill_layer(id = "aoi",
                   source = aoi,
                   fill_color = "#ECB32D",
                   fill_opacity = 0.3, # ajusta al gusto
                   fill_outline_color = "black") |>
    add_line_layer(id           = "aoi-borde",
                   source       = aoi,      # misma fuente
                   line_color   = "black",  # color = "black"
                   line_width   = 2,        # lwd = 2
                   line_opacity = 1) |>
    add_categorical_legend(legend_title = "Dengue",
                           position = "bottom-left",
                           values = c("presence", "pseudoabs"), 
                           colors = c("#E01A59", "#0F9D58")) |>
    add_fullscreen_control(position = "top-left") |> 
    add_navigation_control()
```

## 4 Exploratory Data Analysis

### 4.1 glimpse of your data

Code

``` r
data |>
    dplyr::glimpse()
```

### 4.2 Univariate EDA

Code

``` r
# EDA Univariado ####
skimr::skim(data |> sf::st_drop_geometry())
```

Code

``` r
gtExtras::gt_plt_summary(data |> sf::st_drop_geometry())
```

### 4.3 Multivariate EDA

Code

``` r
library(corrplot)
library(ggplot2)
#library(dplyr)
data |>
    sf::st_drop_geometry() |>
  dplyr::select_if(is.numeric) |>
  cor() |>
  corrplot(method= "number", 
           type="upper",
           order="hclust", 
           tl.col="black")
```

Clustered correlation map of the predictors (`pheatmap::pheatmap()`):

Code

``` r
data |>
  sf::st_drop_geometry() |>
  dplyr::select(dplyr::where(is.numeric)) |>
  stats::cor() |>
  pheatmap::pheatmap(color = rev(grDevices::hcl.colors(100, "Spectral")),
                     breaks = seq(-1, 1, length.out = 101))
```

Code

``` r
library(see) # for plotting
library(ggraph) # needs to be loaded

dat <- data |> 
    sf::st_drop_geometry() |>
    dplyr::select_if(is.numeric) 
plot(correlation::correlation(dat,
                              partial = TRUE)) +
    ggraph::scale_edge_color_continuous(low = "#E01A59", 
                                        high = "#0F9D58")
```

### 4.4 Response Variable

#### 4.4.1 Table

Code

``` r
# Balanceo
data |>
    sf::st_drop_geometry() |>
    dplyr::group_by(class) |> 
    dplyr::count(name = 'frec') |>
    dplyr::ungroup() |>
    dplyr::mutate( Porc= frec/sum(frec)) |>
    gt::gt()
```

#### 4.4.2 Graph

Code

``` r
data |>
    sf::st_drop_geometry() |>
    dplyr::group_by(class) |> 
    dplyr::count(name = 'frec') |>
    dplyr::ungroup() |>
    dplyr::mutate(Porc= frec/sum(frec)) |>
    ggplot2::ggplot(ggplot2::aes(x= class, 
                                 y= Porc)) +
    ggplot2::geom_segment(ggplot2::aes(xend = class, 
                                       y = 0, 
                                       yend=Porc), 
                          color= c("#0F9D58","#E01A59"), 
                          linewidth= 1) +
    ggplot2::geom_point(size=5, 
                        color= c("#0F9D58","#E01A59")) +
    ggplot2::coord_flip() +
    ggplot2::scale_y_continuous(labels = scales::percent_format()) +
    ggplot2::labs(title= 'Porcentaje de Registros de Ae. aegypti', 
                  y = "Porcentaje", 
                  x = "") +
    ggplot2::theme_bw()
```

## 5 Modeling

### 5.1 Train-Test Split

Initial split

Code

``` r
# . Train-Test Split ####
set.seed(12345) # Semilla para aleatorios
split <- data |>
    rsample::initial_split(prop = 0.8, 
                           strata = class)
```

Train

Code

``` r
train <- rsample::training(split)
dim(train)
```

    [1] 1052   11

Test

Code

``` r
test <- rsample::testing(split)
dim(test)
```

    [1] 263  11

### 5.2 Preprocessing

#### 5.2.1 Without Balance

Code

``` r
receta <- train |>
    sf::st_drop_geometry() |>
    #dplyr::select(class, dplyr::starts_with("bio")) |>
    recipes::recipe(class ~ . ) |>## Crea la receta 
    ## Eliminar variables que no usaremos
    # step_rm() |>
    ## Crear nuevas variables (insight desde el EDA)
    #recipes::step_mutate(temperature = temperature/1000) |>
    ## Imputar los datos 
    # step_impute_mean()
    recipes::step_impute_knn(recipes::all_predictors() ) |>
    ## Estandarizacion/Normalizacion de numericas
    recipes::step_normalize(recipes::all_numeric(),
                            -recipes::all_outcomes()) |>
    ## Crear una categoría "otros" que agrupe a categorias pequeñas
    recipes::step_other(recipes::all_nominal(), 
                        -recipes::all_outcomes() , 
                        threshold = 0.07, 
                        other = "otros") |>
    ## Crear una categoría "new" para observaciones con labels "no muestreados"
    recipes::step_novel(recipes::all_nominal(), 
                        -recipes::all_outcomes(), 
                        new_level = "new") |>
    ## Crear variables indicadoras para cada categoría
    recipes::step_dummy(recipes::all_nominal(), 
                        -recipes::all_outcomes()) |>
  #recipes::step_pca(recipes::all_numeric(), threshold = 0.8) |>
    ## Eliminar automáticamente variables con alta correlacion 
    ## para evitar la multicolinealidad xi ~ xj
    recipes::step_corr(recipes::all_numeric(),
                       -recipes::all_outcomes(), 
                       threshold = 0.80) |>
    recipes::step_nzv(all_predictors())
```

Code

``` r
receta 
receta  |>
    recipes::prep() |>
    recipes::bake(new_data = NULL) |>
    dplyr::glimpse()
```

    Rows: 1,052
    Columns: 10
    $ built <dbl> 0.2133747, 0.6255748, 0.6892710, 0.6546535, 0.5038197, 0.6411726…
    $ tree  <dbl> -0.364772404, -0.458443907, -0.459023567, -0.437646675, -0.27321…
    $ ndvi  <dbl> -1.1521940, -1.3719097, -1.3566808, -0.7997275, -0.5952976, -1.2…
    $ prcp  <dbl> -0.55130300, -0.21282169, -0.57604791, -0.81781482, -0.68762308,…
    $ ia    <dbl> 0.072008107, 0.867449550, -0.015336773, -0.894276885, -0.0746415…
    $ ice   <dbl> -0.9011256, -1.7178532, -0.9063295, 1.0272949, -0.3043321, -2.28…
    $ im    <dbl> -0.66918651, -0.06595982, -1.51868677, -1.71467784, -1.99743600,…
    $ pop   <dbl> 0.4377906, 1.0202873, -0.1767964, -0.2880793, 0.1145272, 1.96315…
    $ hfp   <dbl> -1.12204056, 1.98521116, -0.70044267, 0.67597402, -0.66861845, 1…
    $ class <fct> presence, presence, presence, presence, presence, presence, pres…

#### 5.2.2 Balance using Upsampling

Code

``` r
receta_upsamping <- train |>
    sf::st_drop_geometry() |>
    #dplyr::select(class, dplyr::starts_with("bio")) |>
    recipes::recipe(class ~ . ) |>## Crea la receta 
    ## Eliminar variables que no usaremos
    # step_rm() |>
    ## Crear nuevas variables (insight desde el EDA)
    #recipes::step_mutate(temperature = temperature/1000) |>
    ## Imputar los datos 
    # step_impute_mean()
    recipes::step_impute_knn(recipes::all_predictors() ) |>
    ## Estandarizacion/Normalizacion de numericas
    recipes::step_normalize(recipes::all_numeric(),
                            -recipes::all_outcomes()) |>
    ## Crear una categoría "otros" que agrupe a categorias pequeñas
    recipes::step_other(recipes::all_nominal(), 
                        -recipes::all_outcomes() , 
                        threshold = 0.07, 
                        other = "otros") |>
    ## Crear una categoría "new" para observaciones con labels "no muestreados"
    recipes::step_novel(recipes::all_nominal(), 
                        -recipes::all_outcomes(), 
                        new_level = "new") |>
    ## Crear variables indicadoras para cada categoría
    recipes::step_dummy(recipes::all_nominal(), 
                        -recipes::all_outcomes()) |>
  #recipes::step_pca(recipes::all_numeric(), threshold = 0.8) |>
    ## Eliminar automáticamente variables con alta correlacion 
    ## para evitar la multicolinealidad xi ~ xj
    recipes::step_corr(recipes::all_numeric(),
                       -recipes::all_outcomes(), 
                       threshold = 0.80) |>
    recipes::step_nzv(all_predictors()) |> # near zero variance
    ## Balancear usando upsampling
    ## over_ratio implica que vamos a llevar a la clase minoritaria a 
    ## alrededor de 90% de filas que la mayoritaria
    themis::step_upsample(class, 
                          over_ratio= 0.90, 
                          skip= TRUE, 
                          seed = 345)
```

Code

``` r
receta_upsamping 

receta_upsamping  |>
    recipes::prep() |>
    recipes::bake(new_data = NULL) |>
    dplyr::glimpse()
```

#### 5.2.3 Balance with importance_weights

Code

``` r
# peso de las presencias = razon de clases del conjunto de entrenamiento
n_pres <- sum(train$class == "presence")
n_abs  <- sum(train$class == "pseudoabs")
w_pres <- n_abs / n_pres
w_pres
```

    [1] 18.12727

Code

``` r
train_iw <- train |> 
    dplyr::mutate(## crear la variable con los pesos
        case_wts = ifelse(class == "presence", w_pres, 1),
        ## crea el vector de importancia ponderada
        case_wts = recipes::importance_weights(case_wts))
```

Code

``` r
receta_iw <- train_iw |>
  sf::st_drop_geometry() |>
  recipes::recipe(class ~ . ) |>## Crea la receta
  #recipes::step_indicate_na(urban, tree, ia) |>
    ## Eliminar variables que no usaremos
    # step_rm() |>
  
    ## Crear nuevas variables (insight desde el EDA)
    #recipes::step_mutate(temperature = temperature/1000) |>
    ## Imputar los datos 
    # step_impute_mean()
  recipes::step_impute_knn(recipes::all_predictors() ) |>
    ## Estandarizacion/Normalizacion de numericas
  recipes::step_normalize(recipes::all_numeric(), 
                             -recipes::all_outcomes()) |>
    ## Crear una categoría "otros" que agrupe a categorias pequeñas
  recipes::step_other(recipes::all_nominal(), 
                        -recipes::all_outcomes() , 
                        threshold = 0.07, 
                        other = "otros") |>
    ## Crear una categoría "new" para observaciones con labels "no muestreados"
  recipes::step_novel(recipes::all_nominal(), 
                        -recipes::all_outcomes() , 
                        new_level = "new") |>
  ## Crear variables indicadoras para cada categoría
    recipes::step_dummy(recipes::all_nominal(), 
                        -recipes::all_outcomes()) |>
  #recipes::step_pca(recipes::all_numeric(), threshold = 0.8) |>
    ## Crear variables indicadoras para cada categoría
    # recipes::step_dummy(all_nominal(), -all_outcomes() ) |># Dummy
    ## Eliminar automáticamente variables con alta correlacion 
    ## para evitar la multicolinealidad xi ~ xj
  recipes::step_corr(recipes::all_numeric(),
                       -recipes::all_outcomes(), 
                       threshold = 0.8) |>
  recipes::step_nzv(all_predictors())
    ## Tambien podemos eliminar variables con multicolinealidad "a mano"
    #recipes::step_rm(suhi_night, suhi_day,wordcover)
```

Code

``` r
receta_iw

receta_iw |>
    recipes::prep() |>
    recipes::bake(new_data = NULL) |>
    dplyr::glimpse()
```

### 5.3 Hyperparameter Optimization and Training

#### 5.3.1 Resamping (Cross Validation)

##### 5.3.1.1 upsampling

Code

``` r
set.seed(123456789)
library(tidysdm)
sp_block_cv  <- TRUE
if(sp_block_cv == TRUE){
  # Resampling with spatial block cross validation
cv <- spatialsample::spatial_block_cv(train,
                                      method = "random",
                                      repeats = 4,
                                      v = 5)
autoplot(cv) +
    ggplot2::geom_sf(data = aoi,
                     fill = NA,
                     col = "black",
                     lwd = 0.5)
} else{
  # # Resampling with stratify cross validation
cv <- rsample::vfold_cv(train |> sf::st_drop_geometry(), 
                        v = 5, 
                        repeats = 4, 
                        strata = class)
}
```

##### 5.3.1.2 Importancie Weigths

Code

``` r
set.seed(123456789)

library(tidysdm)
sp_block_cv  <- TRUE
if(sp_block_cv == TRUE){
  # Resampling with spatial block cross validation
cv_iw <- spatialsample::spatial_block_cv(train_iw,
                                      method = "random",
                                      repeats = 4,
                                      v = 5)
autoplot(cv_iw) +
    ggplot2::geom_sf(data = aoi,
                     fill = NA,
                     col = "black",
                     lwd = 0.5)
} else{
  # # Resampling with stratify cross validation
cv_iw <- rsample::vfold_cv(train_iw |> sf::st_drop_geometry(), 
                        v = 5, 
                        repeats = 4, 
                        strata = class)
}
```

#### 5.3.2 Metrics

Code

``` r
library(yardstick)
library(tidysdm)
metricas <- yardstick::metric_set(yardstick::sens, # 1a metrica: la que optimiza tune_bayes
                                  roc_auc,
                                  yardstick::spec,
                                  bal_accuracy,
                                  pr_auc, 
                                  accuracy, 
                                  boyce_cont, 
                                  tss_max, 
                                  kap)
metricas
```

#### 5.3.3 Activate Parallelization

Code

``` r
parallel::detectCores(logical=FALSE)

cl <- parallel::makePSOCKcluster(as.integer(Sys.getenv("N_CORES", "25")))
doParallel::registerDoParallel(cl)
```

### 5.4 Model specification

#### 5.4.1 Mexnet

Code

``` r
maxnet_ms <- tidysdm::maxent(feature_classes = tune::tune(),
                              regularization_multiplier = tune::tune())
```

#### 5.4.2 Logistic Regresion

Code

``` r
lr_ms <- parsnip::logistic_reg() |> 
  parsnip::set_engine("glm") |> 
  parsnip::set_mode("classification")
```

#### 5.4.3 Logistic Regresion With ElasticNet

Code

``` r
lre_ms <- parsnip::logistic_reg(penalty = tune(), 
                                 mixture = tune() ) |> 
  parsnip::set_engine("glmnet", 
             family = "binomial") |> 
  parsnip::set_mode("classification")
```

#### 5.4.4 Generalized Additive Model

Code

``` r
gam_ms <- parsnip::gen_additive_mod(select_features = FALSE,
                                     adjust_deg_free = tune::tune()) |>
  parsnip::set_engine("mgcv") |>
  parsnip::set_mode("classification")
```

#### 5.4.5 MARS

Code

``` r
mars_ms <- parsnip::mars(num_terms = tune(), 
                         prod_degree = tune(), 
                         prune_method= tune()) |>
  parsnip::set_engine("earth") |>
  parsnip::set_mode("classification")
```

#### 5.4.6 Naive Bayes

Code

``` r
nbay_ms <- parsnip::naive_Bayes(smoothness = tune::tune())  |>
  parsnip::set_engine("naivebayes") |>
  parsnip::set_mode("classification")
```

#### 5.4.7 K Nearest Neighbor

Code

``` r
knn_ms <- parsnip::nearest_neighbor(neighbors = tune(),
                                    weight_func = tune(),
                                    dist_power = tune()) |>
  parsnip::set_engine("kknn") |>
  parsnip::set_mode("classification")
```

#### 5.4.8 Decision Tree

Code

``` r
dt_ms <- parsnip::decision_tree(cost_complexity = parsnip::tune(),
                                tree_depth = parsnip::tune(),
                                min_n = parsnip::tune()) |>
  parsnip::set_engine("rpart") |>
  parsnip::set_mode("classification")

dt_ms
```

#### 5.4.9 Random Forest

https://www.tidymodels.org/find/parsnip/
https://parsnip.tidymodels.org//reference/details_rand_forest_ranger.html

Code

``` r
rf_ms <- parsnip::rand_forest(mtry = tune(), 
                              trees = tune(), 
                              min_n = tune() ) |>
    parsnip::set_engine("ranger", 
                        # opciones específicas del engine 
                        importance = "impurity") |>
    parsnip::set_mode("classification")

rf_ms
```

    Random Forest Model Specification (classification)

    Main Arguments:
      mtry = tune()
      trees = tune()
      min_n = tune()

    Engine-Specific Arguments:
      importance = impurity

    Computational engine: ranger 

#### 5.4.10 LightGBM

Code

``` r
library(bonsai)
lgbm_ms <- parsnip::boost_tree(mtry = tune::tune(), 
                               trees = tune::tune(), 
                               tree_depth = tune::tune(),
                               loss_reduction = tune::tune(), 
                               learn_rate= tune::tune()) |>
    parsnip::set_engine("lightgbm") |>
    parsnip::set_mode("classification")
```

#### 5.4.11 XGBoost

Code

``` r
xgb_ms <- parsnip::boost_tree(mtry = tune::tune(), 
                              trees = tune::tune(), 
                              tree_depth = tune::tune(),
                              loss_reduction = tune::tune(), 
                              learn_rate= tune::tune()) |>
    parsnip::set_engine("xgboost",
                        nthread= 2) |>
    parsnip::set_mode("classification")
```

#### 5.4.12 Multilayer Perceptron (Neural Network)

Code

``` r
library(nnet)
mlp_ms <- parsnip::mlp(hidden_units = tune::tune(),
                       penalty = tune::tune(),
                       epochs = tune::tune()) |>
    parsnip::set_engine("nnet") |>
    parsnip::set_mode("classification")
```

### 5.5 Workflow

#### 5.5.1 Without data balancing

##### 5.5.1.1 MaxNet

Code

``` r
maxnet_wflow    <- workflows::workflow() |> 
  workflows::add_recipe(receta) |> 
  workflows::add_model(maxnet_ms)
```

##### 5.5.1.2 Logistic Regression

Code

``` r
lr_wflow    <- workflows::workflow() |> 
  workflows::add_recipe(receta) |> 
  workflows::add_model(lr_ms)
```

##### 5.5.1.3 Logistic Regresion With ElasticNet

Code

``` r
rle_wflow <- workflows::workflow() |>
    workflows::add_recipe(receta) |>
    workflows::add_model(lre_ms)
rle_wflow
```

##### 5.5.1.4 Generalized Additive Model

Code

``` r
pred_vars   <- recipes::prep(receta) |> 
  recipes::bake(new_data = NULL) |>
  dplyr::select(-class) |> 
  names()
gam_formula <- reformulate(paste0("s(", pred_vars, ", k = 3)"), 
                           response = "class")
gam_wflow <- workflows::workflow() |> 
  workflows::add_recipe(receta) |> 
  workflows::add_model(gam_ms, formula = gam_formula)
```

##### 5.5.1.5 MARS

Code

``` r
mars_wflow <- workflows::workflow() |>
    workflows::add_recipe(receta) |>
    workflows::add_model(mars_ms)
mars_wflow
```

##### 5.5.1.6 Naive Bayes

Code

``` r
nbay_wflow <- workflows::workflow() |>
    workflows::add_recipe(receta) |>
    workflows::add_model(nbay_ms)
nbay_wflow
```

##### 5.5.1.7 K Nearest Neighbor

Code

``` r
knn_wflow <- workflows::workflow() |>
    workflows::add_recipe(receta |> 
                              step_sample(size = 5000)) |>
    workflows::add_model(knn_ms)
knn_wflow
```

##### 5.5.1.8 Decision Tree

Code

``` r
dt_wflow <- workflows::workflow() |>
  workflows::add_recipe(receta) |>
  workflows::add_model(dt_ms) 
dt_wflow
```

##### 5.5.1.9 Random Forest

Code

``` r
rf_wflow <- workflows::workflow() |>
  workflows::add_recipe(receta) |>
  workflows::add_model(rf_ms) 
rf_wflow 
```

    ══ Workflow ════════════════════════════════════════════════════════════════════
    Preprocessor: Recipe
    Model: rand_forest()

    ── Preprocessor ────────────────────────────────────────────────────────────────
    7 Recipe Steps

    • step_impute_knn()
    • step_normalize()
    • step_other()
    • step_novel()
    • step_dummy()
    • step_corr()
    • step_nzv()

    ── Model ───────────────────────────────────────────────────────────────────────
    Random Forest Model Specification (classification)

    Main Arguments:
      mtry = tune()
      trees = tune()
      min_n = tune()

    Engine-Specific Arguments:
      importance = impurity

    Computational engine: ranger 

##### 5.5.1.10 LightGBM

Code

``` r
lgbm_wflow <- workflows::workflow() |>
    workflows::add_recipe(receta) |>
    workflows::add_model(lgbm_ms) 
lgbm_wflow
```

    ══ Workflow ════════════════════════════════════════════════════════════════════
    Preprocessor: Recipe
    Model: boost_tree()

    ── Preprocessor ────────────────────────────────────────────────────────────────
    7 Recipe Steps

    • step_impute_knn()
    • step_normalize()
    • step_other()
    • step_novel()
    • step_dummy()
    • step_corr()
    • step_nzv()

    ── Model ───────────────────────────────────────────────────────────────────────
    Boosted Tree Model Specification (classification)

    Main Arguments:
      mtry = tune::tune()
      trees = tune::tune()
      tree_depth = tune::tune()
      learn_rate = tune::tune()
      loss_reduction = tune::tune()

    Computational engine: lightgbm 

##### 5.5.1.11 XGBoost

Code

``` r
xgb_wflow <- workflows::workflow() |> 
    workflows::add_recipe(receta) |> 
    workflows::add_model(xgb_ms) 

xgb_wflow
```

    ══ Workflow ════════════════════════════════════════════════════════════════════
    Preprocessor: Recipe
    Model: boost_tree()

    ── Preprocessor ────────────────────────────────────────────────────────────────
    7 Recipe Steps

    • step_impute_knn()
    • step_normalize()
    • step_other()
    • step_novel()
    • step_dummy()
    • step_corr()
    • step_nzv()

    ── Model ───────────────────────────────────────────────────────────────────────
    Boosted Tree Model Specification (classification)

    Main Arguments:
      mtry = tune::tune()
      trees = tune::tune()
      tree_depth = tune::tune()
      learn_rate = tune::tune()
      loss_reduction = tune::tune()

    Engine-Specific Arguments:
      nthread = 2

    Computational engine: xgboost 

##### 5.5.1.12 Multilayer Perceptron (Neural Network)

Code

``` r
mlp_wflow <- workflows::workflow() |>
    workflows::add_recipe(receta) |>
    workflows::add_model(mlp_ms)
mlp_wflow
```

#### 5.5.2 With data balancing

##### 5.5.2.1 MaxNet

Code

``` r
maxnet_wflow_up    <- workflows::workflow() |> 
  workflows::add_recipe(receta_upsamping) |> 
  workflows::add_model(maxnet_ms)
```

##### 5.5.2.2 Logistic Regresion

Code

``` r
lr_wflow_up    <- workflows::workflow() |> 
  workflows::add_recipe(receta_upsamping) |> 
  workflows::add_model(lr_ms)
```

##### 5.5.2.3 Logistic Regresion With ElasticNet

Code

``` r
rle_wflow_up <- workflows::workflow() |>
    workflows::add_recipe(receta_upsamping) |>
    workflows::add_model(lre_ms)
rle_wflow_up
```

##### 5.5.2.4 Generalized Additive Model

Code

``` r
pred_vars   <- recipes::prep(receta) |> 
  recipes::bake(new_data = NULL) |>
  dplyr::select(-class) |> 
  names()
gam_formula <- reformulate(paste0("s(", pred_vars, ", k = 3)"), 
                           response = "class")
gam_wflow_up <- workflows::workflow() |>
  workflows::add_recipe(receta_upsamping) |> 
  workflows::add_model(gam_ms, formula = gam_formula)
```

##### 5.5.2.5 MARS

Code

``` r
mars_wflow_up <- workflows::workflow() |>
    workflows::add_recipe(receta_upsamping) |>
    workflows::add_model(mars_ms)
mars_wflow_up
```

##### 5.5.2.6 Naive Bayes

Code

``` r
nbay_wflow_up <- workflows::workflow() |>
    workflows::add_recipe(receta_upsamping) |>
    workflows::add_model(nbay_ms)
nbay_wflow_up
```

##### 5.5.2.7 K Nearest Neighbor

Code

``` r
knn_wflow_up <- workflows::workflow() |>
    workflows::add_recipe(receta_upsamping |> 
                              step_sample(size = 5000)) |>
    workflows::add_model(knn_ms)
knn_wflow_up
```

##### 5.5.2.8 Decision Tree

Code

``` r
dt_wflow_iw <- workflows::workflow() |>
  workflows::add_recipe(receta_iw) |>
  workflows::add_model(dt_ms) |>
  workflows::add_case_weights(case_wts)
dt_wflow_iw
```

##### 5.5.2.9 Random Forest

Code

``` r
rf_wflow_iw <- workflows::workflow() |>
  workflows::add_recipe(receta_iw) |>
  workflows::add_model(rf_ms) |>
  workflows::add_case_weights(case_wts)
rf_wflow_iw 
```

##### 5.5.2.10 LightGBM

Code

``` r
lgbm_wflow_up <- workflows::workflow() |>
    workflows::add_recipe(receta_upsamping) |>
    workflows::add_model(lgbm_ms) 
lgbm_wflow_up
```

##### 5.5.2.11 XGBoost

Code

``` r
xgb_wflow_iw <- workflows::workflow() |> 
    workflows::add_recipe(receta_iw) |> 
    workflows::add_model(xgb_ms) |> 
    workflows::add_case_weights(case_wts) ## Aquí agregamos los pesos

xgb_wflow_iw 
```

##### 5.5.2.12 Multilayer Perceptron (Neural Network)

Code

``` r
mlp_wflow_up <- workflows::workflow() |>
    workflows::add_recipe(receta_upsamping) |>
    workflows::add_model(mlp_ms)
mlp_wflow_up
```

### 5.6 Hyperparameter tuning

#### 5.6.1 Search Grid

##### 5.6.1.1 MaxNet

Code

``` r
set.seed(12345789)
maxnet_grid <- maxnet_ms |>
  workflowsets::extract_parameter_set_dials() |>
  recipes::update(feature_classes = tidysdm::feature_classes(values = c("l",
                                                                        "lq",
                                                                        "lqp",
                                                                        "lqph",
                                                                        "lqpht")),
                  regularization_multiplier = tidysdm::regularization_multiplier(range = c(0.5,4))) |>
  dials::grid_space_filling(size = 100)
```

##### 5.6.1.2 Logistic Regresion

##### 5.6.1.3 Logistic Regresion with Elasticnet (LRE)

Code

``` r
set.seed(12345789)
lre_grid <- crossing(penalty = c(0.1, 0.01, 0.001),
                     mixture = c(0.1, 0.3, 0.6, 0.9))

lre_grid 
```

##### 5.6.1.4 Generalized Additive Model

Code

``` r
set.seed(12345789)
gam_grid <- gam_ms |>
  workflowsets::extract_parameter_set_dials() |>
  dials::grid_space_filling(size = 100)
```

##### 5.6.1.5 Multivariate Adaptative Regresion Splines (MARS)

Code

``` r
set.seed(12345789)
mars_grid <- tidyr::crossing(num_terms= 3:7, 
                             prod_degree= 1:2, 
                             prune_method= c('backward', 'forward'))


mars_grid 
```

##### 5.6.1.6 Naive Bayes

Code

``` r
set.seed(12345789)
library(discrim)
nbay_grid <- tibble::tibble(smoothness= seq(from = 0.5, to = 2, by = 0.1))

nbay_grid 
```

##### 5.6.1.7 K Nearest Neighbor

Code

``` r
set.seed(12345789)
knn_grid <- knn_ms |>
    workflowsets::extract_parameter_set_dials() |>
    recipes::update(weight_func = dials::weight_func(c("biweight",
                                                       "rectangular"))) |>
    dials::grid_space_filling(size = 100)

knn_grid 
```

##### 5.6.1.8 Decision Tree

Code

``` r
set.seed(12345789)
dt_grid <- dt_ms |>
  workflowsets::extract_parameter_set_dials() |>
  recipes::update(
                  #tree_depth = dials::tree_depth(range= c(1, 8)),
                  # 
                  #tree_depth= dials::tree_depth(range= c(3, 8)),
                  # porcentajes de un dígito (1% o 2% a 5%)
                  min_n = dials::min_n(range = c(3, 15))
                  ) |>
  dials::grid_space_filling(size = 100)
dt_grid
```

##### 5.6.1.9 Random Forest

Code

``` r
set.seed(12345789)
rf_grid <- rf_ms |>
  workflowsets::extract_parameter_set_dials() |>
  recipes::update(# porcentajes de las filas (0.5% min y 5% max)
                  min_n = dials::min_n(range =  c(3, 15)),
                  ## 18 columnas sqrt(10, 11) = 3 aprox 4, min = 3-1 = 2, max = 3 +3
                  mtry = dials::mtry(range = c(2, 6)),
                  ##
                  trees = dials::trees(range = c(100, 1000))) |>
  dials::grid_space_filling(size = 100)
rf_grid
```

##### 5.6.1.10 LightGBM

Code

``` r
set.seed(12345789)
lgbm_grid <- lgbm_ms |>
    ## preguntamos los parametros tuneables del modelo
    workflowsets::extract_parameter_set_dials() |>
    ## Vamos a definir un rango para el min_n y mtry
    recipes::update(
        ## 17 columnas sqrt(10, 11) = 4 aprox 4, min = 3-1 = 2, max = 3 +3
        mtry = dials::mtry(range= c(2, 6)),
        ## Cantidad de árboles en el proceso de boosting
        ### Cantidad de arboles (suele ser cantidades grandes)
        trees= dials::trees(range = c(100, 1000)),
        ## Profundidad de cada arbol
        tree_depth= dials::tree_depth(range= c(3, 6))
        ## Los otros hiperparam los dejamos por default
    ) |>
    ## En Boosting se suelen tener mallas grandes, porque estos modelos
    ## son muy sensibles a los hiperparametros y ademas tienen una 
    ## gran cantidad de hiperparametros
    #grid_latin_hypercube(size = 40)
    dials::grid_space_filling(size = 100)

lgbm_grid 
```

##### 5.6.1.11 XGBoost

Code

``` r
set.seed(12345)
xgb_grid <- xgb_ms |>
    ## preguntamos los parametros tuneables del modelo
    workflowsets::extract_parameter_set_dials() |>
    ## Vamos a definir un rango para el min_n y mtry
    recipes::update(
        ## 18 columnas sqrt(10, 11) = 3 aprox 4, min = 3-1, max = 3 +3
        mtry = dials::mtry(range= c(2, 6)),
        ## Cantidad de árboles en el proceso de boosting
        trees= dials::trees(range = c(100, 1000)),
        ## Profundidad de cada arbol
        tree_depth= dials::tree_depth(range= c(3, 6))
        ## Los otros hiperparam los dejamos por default
    ) |> 
    ## En Boosting se suelen tener mallas grandes, porque estos modelos
    ## son muy sensibles a los hiperparametros y ademas tienen una 
    ## gran cantidad de hiperparametros
    #grid_latin_hypercube(size = 40)
    dials::grid_space_filling(size = 100)

xgb_grid 
```

##### 5.6.1.12 Multilayer Perceptron (Neural Network)

Code

``` r
set.seed(12345789)
mlp_grid <- mlp_ms |>
    workflowsets::extract_parameter_set_dials() |>
    ## dataset pequeño (100 filas train): mantenemos la red chica
    recipes::update(
        hidden_units = dials::hidden_units(range = c(1, 8)),
        penalty = dials::penalty(range = c(-4, 0)),
        epochs = dials::epochs(range = c(50, 300))
    ) |>
    dials::grid_space_filling(size = 100)

mlp_grid 
```

#### 5.6.2 Search Mesh Training with Cross Validation

##### 5.6.2.1 Without data balancing

###### 5.6.2.1.1 Maxnet

Code

``` r
maxnet_pset <- maxnet_ms |>
    workflowsets::extract_parameter_set_dials() |>
    recipes::update(
        feature_classes = tidysdm::feature_classes(values = c("l","lq",
                                                              "lqp",
                                                              "lqph","lqpht")),
        regularization_multiplier = tidysdm::regularization_multiplier(range = c(0.5, 4))
    )

tictoc::tic(); set.seed(12345)
maxnet_tuned <- tune::tune_bayes(maxnet_wflow, 
                                 resamples = cv, 
                                 param_info = maxnet_pset,
                                 initial = 15,
                                 iter = 25,
                                 metrics = metricas, 
                                 control = tune::control_bayes(allow_par = T, 
                                                               save_pred = T,
                                                               no_improve = 10, 
                                                               verbose = FALSE))
tictoc::toc()
```

###### 5.6.2.1.2 Logistic Regresion

Code

``` r
tictoc::tic(); set.seed(12345)
#lr_res <- tune::tune_grid(lr_wflow, 
#                              resamples = cv, 
#                              metrics = metricas,
#                              control = tune::control_resamples(
#                                                                 save_pred = T))
lr_tuned <- tune::fit_resamples(lr_wflow, 
                              resamples = cv, 
                              metrics = metricas,
                              control = tune::control_resamples(save_pred = T))
tictoc::toc()
```

###### 5.6.2.1.3 Logistic Regresion ElasticNet

Code

``` r
## penalty en escala log10: 0.001-0.1 -> range log10 = c(-3, -1)
lre_pset <- dials::parameters(
    dials::penalty(range = c(-3, -1)),
    dials::mixture(range = c(0.1, 0.9))
)

tictoc::tic()
set.seed(12345)
lre_tuned <- tune::tune_bayes(rle_wflow, ## Modelo
                              resamples = cv, ## Crossvalidation
                              param_info = lre_pset, ## Espacio de búsqueda
                              initial = 15,
                              iter = 25,
                              metrics = metricas, ## Metricas
                              control = tune::control_bayes(allow_par = T, save_pred = T,
                                                            no_improve = 10, verbose = FALSE))
tictoc::toc()
```

###### 5.6.2.1.4 Generalized Additive Model

Code

``` r
gam_pset <- gam_ms |>
    workflowsets::extract_parameter_set_dials()

tictoc::tic(); set.seed(12345)
gam_tuned <- tune::tune_bayes(gam_wflow, 
                              resamples = cv, 
                              param_info = gam_pset,
                              initial = 15,
                              iter = 25,
                              metrics = metricas, 
                              control = tune::control_bayes(allow_par = T, save_pred = T,
                                                            no_improve = 10, verbose = FALSE))
tictoc::toc()
```

###### 5.6.2.1.5 Multivariate Adaptative Regresion Splines (MARS)

Code

``` r
mars_pset <- dials::parameters(
    dials::num_terms(range = c(3, 12)),
    dials::prod_degree(range = c(1, 2)),
    dials::prune_method(values = c('backward', 'forward'))
)

tictoc::tic()
set.seed(12345)
mars_tuned <- tune::tune_bayes(mars_wflow, ## Modelo
                               resamples = cv, ## Crossvalidation
                               param_info = mars_pset, ## Espacio de búsqueda
                               initial = 15,
                               iter = 25,
                               metrics = metricas, ## Metricas
                               control = tune::control_bayes(allow_par = T, save_pred = T,
                                                             no_improve = 10, verbose = FALSE))
tictoc::toc()
```

###### 5.6.2.1.6 Naive Bayes

Code

``` r
#nbay_pset <- dials::parameters(dials::Laplace(range = c(0.5, 3)))
nbay_pset <- dials::parameters(dials::smoothness(range = c(0.5, 2)))
tictoc::tic()
set.seed(12345)
nbay_tuned <- tune::tune_bayes(nbay_wflow, ## Modelo
                               resamples = cv, ## Crossvalidation
                               param_info = nbay_pset, ## Espacio de búsqueda
                               initial = 15,
                               iter = 25,
                               metrics = metricas, ## Metricas
                               control = tune::control_bayes(allow_par = T, save_pred = T,
                                                             no_improve = 10, verbose = FALSE))
tictoc::toc()
```

###### 5.6.2.1.7 K Nearest Neighbor

Code

``` r
knn_pset <- knn_ms |>
    workflowsets::extract_parameter_set_dials() |>
    recipes::update(weight_func = dials::weight_func(c("biweight", "rectangular")))

tictoc::tic()
set.seed(12345)
library(kknn)
knn_tuned <- tune::tune_bayes(knn_wflow, ## Modelo
                              resamples = cv, ## Crossvalidation
                              param_info = knn_pset, ## Espacio de búsqueda
                              initial = 15,
                              iter = 25,
                              metrics = metricas, ## Metricas
                              control = tune::control_bayes(allow_par = T, save_pred = T,
                                                            no_improve = 10, verbose = FALSE))
tictoc::toc()
```

###### 5.6.2.1.8 Decision Tree

Code

``` r
dt_pset <- dt_ms |>
    workflowsets::extract_parameter_set_dials() |>
    recipes::update(min_n = dials::min_n(range = c(2, 15)))

tictoc::tic()
set.seed(12345)
dt_tuned <- tune::tune_bayes(dt_wflow, ## Modelo
                             resamples = cv, ## Crossvalidation
                             param_info = dt_pset, ## Espacio de búsqueda
                             initial = 15,
                             iter = 25,
                             metrics = metricas, ## Metricas
                             control = tune::control_bayes(allow_par = T, save_pred = T,
                                                           no_improve = 10, verbose = FALSE))
tictoc::toc()
```

###### 5.6.2.1.9 Random Forest

Code

``` r
rf_pset <- rf_ms |>
    workflowsets::extract_parameter_set_dials() |>
    recipes::update(
        min_n = dials::min_n(range = c(2, 6)),
        mtry = dials::mtry(range = c(2, 9)),
        trees = dials::trees(range = c(100, 1000))
    )

tictoc::tic()
set.seed(12345)
rf_tuned <- tune::tune_bayes(rf_wflow, ## Modelo
                             resamples = cv, ## Crossvalidation
                             param_info = rf_pset, ## Espacio de búsqueda
                             initial = 15,
                             iter = 25,
                             metrics = metricas, ## Metricas
                             control = tune::control_bayes(allow_par = T, save_pred = T,
                                                           no_improve = 10, verbose = FALSE))
tictoc::toc()
```

###### 5.6.2.1.10 LightGBM

Code

``` r
lgbm_pset <- lgbm_ms |>
    workflowsets::extract_parameter_set_dials() |>
    recipes::update(
        mtry = dials::mtry(range = c(2, 9)),
        trees = dials::trees(range = c(100, 1000)),
        tree_depth = dials::tree_depth(range = c(3, 10))
    )

tictoc::tic()
set.seed(12345)
lgbm_tuned <- tune::tune_bayes(lgbm_wflow, ## Modelo
                               resamples = cv, ## Crossvalidation
                               param_info = lgbm_pset, ## Espacio de búsqueda
                               initial = 15,
                               iter = 25,
                               metrics = metricas, ## Metricas
                               control = tune::control_bayes(allow_par = T, save_pred = T,
                                                             no_improve = 10, verbose = FALSE))
tictoc::toc()
```

###### 5.6.2.1.11 XGBoost

Code

``` r
xgb_pset <- xgb_ms |>
    workflowsets::extract_parameter_set_dials() |>
    recipes::update(
        mtry = dials::mtry(range = c(2, 9)),
        trees = dials::trees(range = c(100, 1000)),
        tree_depth = dials::tree_depth(range = c(3, 10))
    )

tictoc::tic()
set.seed(12345)
xgb_tuned <- tune::tune_bayes(xgb_wflow, ## Modelo
                              resamples = cv, ## Crossvalidation
                              param_info = xgb_pset, ## Espacio de búsqueda
                              initial = 15,
                              iter = 25,
                              metrics = metricas, ## Metricas
                              control = tune::control_bayes(allow_par = T, save_pred = T,
                                                            no_improve = 10, verbose = FALSE))
tictoc::toc()
```

###### 5.6.2.1.12 Multilayer Perceptron (Neural Network)

Code

``` r
## Espacio de búsqueda (mismo rango que mlp_grid, sin fijar la malla)
mlp_pset <- mlp_ms |>
    workflowsets::extract_parameter_set_dials() |>
    recipes::update(
        hidden_units = dials::hidden_units(range = c(1, 8)),
        penalty = dials::penalty(range = c(-4, 0)),
        epochs = dials::epochs(range = c(50, 300))
    )

tictoc::tic()
set.seed(12345)
mlp_tuned <- tune::tune_bayes(mlp_wflow, ## Modelo
                              resamples = cv, ## Crossvalidation
                              param_info = mlp_pset, ## Espacio de búsqueda
                              initial = 15, ## Puntos iniciales (space-filling)
                              iter = 25, ## Iteraciones de optimización bayesiana
                              metrics = metricas, ## Metricas
                              control = tune::control_bayes(allow_par = T,
                                                            save_pred = T,
                                                            no_improve = 10,
                                                            verbose = FALSE))
tictoc::toc()
```

##### 5.6.2.2 With data balancing

###### 5.6.2.2.1 Maxnet

Code

``` r
tictoc::tic(); set.seed(12345)
maxnet_tuned_wdb <- tune::tune_bayes(maxnet_wflow_up, 
                                     resamples = cv, 
                                     param_info = maxnet_pset,
                                     initial = 15,
                                     iter = 25,
                                     metrics = metricas, 
                                     control = tune::control_bayes(allow_par = T, save_pred = T,
                                                                   no_improve = 10, verbose = FALSE))
tictoc::toc()
```

###### 5.6.2.2.2 Logistic Regresion

Code

``` r
tictoc::tic(); set.seed(12345)
lr_tuned_wdb <- tune::fit_resamples(lr_wflow_up, 
                                  resamples = cv,
                                  metrics = metricas,
                                  control = tune::control_resamples(save_pred = T))
tictoc::toc()
```

###### 5.6.2.2.3 Generalized Additive Model

Code

``` r
tictoc::tic(); set.seed(12345)
gam_tuned_wdb <- tune::tune_bayes(gam_wflow_up, 
                                  resamples = cv, 
                                  param_info = gam_pset,
                                  initial = 15,
                                  iter = 25,
                                  metrics = metricas, 
                                  control = tune::control_bayes(allow_par = T, save_pred = T,
                                                                no_improve = 10, verbose = FALSE))
tictoc::toc()
```

###### 5.6.2.2.4 Logistic Regresion ElasticNet

Code

``` r
tictoc::tic()
set.seed(12345)
lre_tuned_wdb <- tune::tune_bayes(rle_wflow_up, ## Modelo
                                  resamples = cv, ## Crossvalidation
                                  param_info = lre_pset, ## mismo espacio de búsqueda
                                  initial = 15,
                                  iter = 25,
                                  metrics = metricas, ## Metricas
                                  control = tune::control_bayes(allow_par = T, save_pred = T,
                                                                no_improve = 10, verbose = FALSE))
tictoc::toc()
```

###### 5.6.2.2.5 Multivariate Adaptative Regresion Splines (MARS)

Code

``` r
tictoc::tic()
set.seed(12345)
mars_tuned_wdb <- tune::tune_bayes(mars_wflow_up, ## Modelo
                                   resamples = cv, ## Crossvalidation
                                   param_info = mars_pset, ## mismo espacio de búsqueda
                                   initial = 15,
                                   iter = 25,
                                   metrics = metricas, ## Metricas
                                   control = tune::control_bayes(allow_par = T, save_pred = T,
                                                                 no_improve = 10, verbose = FALSE))
tictoc::toc()
```

###### 5.6.2.2.6 Naive Bayes

Code

``` r
tictoc::tic()
set.seed(12345)
nbay_tuned_wdb <- tune::tune_bayes(nbay_wflow_up, ## Modelo
                                   resamples = cv, ## Crossvalidation
                                   param_info = nbay_pset, ## mismo espacio de búsqueda
                                   initial = 15,
                                   iter = 25,
                                   metrics = metricas, ## Metricas
                                   control = tune::control_bayes(allow_par = T, 
                                                                 save_pred = T,
                                                                 no_improve = 10, 
                                                                 verbose = FALSE))
tictoc::toc()
```

###### 5.6.2.2.7 K Nearest Neighbor

Code

``` r
tictoc::tic()
set.seed(12345)
library(kknn)
knn_tuned_wdb <- tune::tune_bayes(knn_wflow_up, ## Modelo
                                  resamples = cv, ## Crossvalidation
                                  param_info = knn_pset, ## mismo espacio de búsqueda
                                  initial = 15,
                                  iter = 25,
                                  metrics = metricas, ## Metricas
                                  control = tune::control_bayes(allow_par = T, save_pred = T,
                                                                no_improve = 10, verbose = FALSE))
tictoc::toc()
```

###### 5.6.2.2.8 Decision Tree

Code

``` r
tictoc::tic()
set.seed(12345)
dt_tuned_wdb <- tune::tune_bayes(dt_wflow_iw, ## Modelo
                                 resamples = cv_iw, ## Crossvalidation
                                 param_info = dt_pset, ## mismo espacio de búsqueda
                                 initial = 15,
                                 iter = 25,
                                 metrics = metricas, ## Metricas
                                 control = tune::control_bayes(allow_par = T, save_pred = T,
                                                               no_improve = 10, verbose = FALSE))
tictoc::toc()
```

###### 5.6.2.2.9 Random Forest

Code

``` r
tictoc::tic()
set.seed(12345)
rf_tuned_wdb <- tune::tune_bayes(rf_wflow_iw, ## Modelo
                                 resamples = cv_iw, ## Crossvalidation
                                 param_info = rf_pset, ## mismo espacio de búsqueda
                                 initial = 15,
                                 iter = 25,
                                 metrics = metricas, ## Metricas
                                 control = tune::control_bayes(allow_par = T, save_pred = T,
                                                               no_improve = 10, verbose = FALSE))
tictoc::toc()
```

###### 5.6.2.2.10 LightGBM

Code

``` r
tictoc::tic()
set.seed(12345)
lgbm_tuned_wdb <- tune::tune_bayes(lgbm_wflow_up, ## Modelo
                                   resamples = cv, ## Crossvalidation
                                   param_info = lgbm_pset, ## mismo espacio de búsqueda
                                   initial = 15,
                                   iter = 25,
                                   metrics = metricas, ## Metricas
                                   control = tune::control_bayes(allow_par = T, save_pred = T,
                                                                 no_improve = 10, verbose = FALSE))
tictoc::toc()
```

###### 5.6.2.2.11 XGBoost

Code

``` r
tictoc::tic()
set.seed(12345)
xgb_tuned_wdb <- tune::tune_bayes(xgb_wflow_iw, ## Modelo
                                  resamples = cv_iw, ## Crossvalidation
                                  param_info = xgb_pset, ## mismo espacio de búsqueda
                                  initial = 15,
                                  iter = 25,
                                  metrics = metricas, ## Metricas
                                  control = tune::control_bayes(allow_par = T, save_pred = T,
                                                                no_improve = 10, verbose = FALSE))
tictoc::toc()
```

###### 5.6.2.2.12 Multilayer Perceptron (Neural Network)

Code

``` r
tictoc::tic()
set.seed(12345)
mlp_tuned_wdb <- tune::tune_bayes(mlp_wflow_up, ## Modelo
                                  resamples = cv, ## Crossvalidation
                                  param_info = mlp_pset, ## mismo espacio de búsqueda
                                  initial = 15, ## Puntos iniciales (space-filling)
                                  iter = 25, ## Iteraciones de optimización bayesiana
                                  metrics = metricas, ## Metricas
                                  control = tune::control_bayes(allow_par = T,
                                                                save_pred = T,
                                                                no_improve = 10,
                                                                verbose = FALSE))
tictoc::toc()
```

#### 5.6.3 Best Metrics

##### 5.6.3.1 MaxNet

Code

``` r
tune::show_best(maxnet_tuned, 
                metric = 'spec', n = 10)
```

Code

``` r
tune::show_best(maxnet_tuned_wdb, 
                metric = 'spec', 
                n = 10)
```

##### 5.6.3.2 Logistic Regresion

Code

``` r
tune::show_best(lr_tuned)
```

Code

``` r
tune::show_best(lr_tuned_wdb)
```

##### 5.6.3.3 Logistic Regresion with ElasticNet

Code

``` r
tune::show_best(lre_tuned, metric = 'spec', n = 10)
```

Code

``` r
tune::show_best(lre_tuned_wdb, metric = 'spec', n = 10)
```

##### 5.6.3.4 Generalized Additive Model

Code

``` r
tune::show_best(gam_tuned, metric = 'spec', n = 10)
```

Code

``` r
tune::show_best(gam_tuned_wdb, metric = 'spec', n = 10)
```

##### 5.6.3.5 Multivariate Adaptative Regresion Spline

Code

``` r
tune::show_best(mars_tuned, metric = 'spec', n = 10)
```

Code

``` r
tune::show_best(mars_tuned_wdb, metric = 'spec', n = 10)
```

##### 5.6.3.6 Naive Bayes

Code

``` r
tune::show_best(nbay_tuned, metric = 'spec', n = 10)
```

Code

``` r
tune::show_best(nbay_tuned_wdb, metric = 'spec', n = 10)
```

##### 5.6.3.7 K Nearest Neighbor

Code

``` r
tune::show_best(knn_tuned, metric = 'spec', n = 10)
```

Code

``` r
tune::show_best(knn_tuned_wdb, metric = 'spec', n = 10)
```

##### 5.6.3.8 Decision Tree

Code

``` r
tune::show_best(dt_tuned, metric = 'spec', n = 10)
```

Code

``` r
tune::show_best(dt_tuned_wdb, metric = 'spec', n = 10)
```

##### 5.6.3.9 Random Forest

Code

``` r
tune::show_best(rf_tuned, metric = 'spec', n = 10)
```

Code

``` r
tune::show_best(rf_tuned_wdb, metric = 'spec', n = 10)
```

##### 5.6.3.10 LightGBM

Code

``` r
tune::show_best(lgbm_tuned, metric = 'spec', n = 10)
```

Code

``` r
tune::show_best(lgbm_tuned_wdb, metric = 'spec', n = 10)
```

##### 5.6.3.11 XGBoost

Code

``` r
tune::show_best(xgb_tuned, metric = 'spec', n = 10)
```

Code

``` r
tune::show_best(xgb_tuned_wdb, metric = 'spec', n = 10)
```

##### 5.6.3.12 Multilayer Perceptron (Neural Network)

Code

``` r
tune::show_best(mlp_tuned, metric = 'spec', n = 10)
```

Code

``` r
tune::show_best(mlp_tuned_wdb, metric = 'spec', n = 10)
```

## 6 Final Model

### 6.1 Defining the Best Hyperparameter Combination

In this workflow, the best hyperparameter combination was defined using
sensitivity, since the goal is to predict more accurately where *Ae.
aegypti* are present.

#### 6.1.1 MaxNet

Code

``` r
maxnet_pars_fin <- tune::select_best(maxnet_tuned, 
                                   metric = "sens")
maxnet_pars_fin
```

Code

``` r
maxnet_pars_fin_wdb <- tune::select_best(maxnet_tuned_wdb, 
                                         metric = "sens")
maxnet_pars_fin_wdb
```

#### 6.1.2 Logistic Regresion

Code

``` r
lr_pars_fin <- tune::select_best(lr_tuned, 
                                   metric = "sens")
lr_pars_fin
```

Code

``` r
lr_pars_fin_wdb <- tune::select_best(lr_tuned_wdb, 
                                   metric = "sens")
lr_pars_fin_wdb
```

#### 6.1.3 Logistic Regresion ElasticNet

Code

``` r
lre_pars_fin <- tune::select_best(lre_tuned, 
                                   metric = "sens")
lre_pars_fin
```

Code

``` r
lre_pars_fin_wdb <- tune::select_best(lre_tuned_wdb, 
                                   metric = "sens")
lre_pars_fin_wdb
```

#### 6.1.4 Generalized Additive Model

Code

``` r
gam_pars_fin <- tune::select_best(gam_tuned, 
                                   metric = "sens")
gam_pars_fin
```

Code

``` r
gam_pars_fin_wdb <- tune::select_best(gam_tuned_wdb, 
                                   metric = "sens")
gam_pars_fin_wdb
```

#### 6.1.5 Multivariate Adaptative Regresion Splines (MARS)

Code

``` r
mars_pars_fin <- tune::select_best(mars_tuned, 
                                   metric = "sens")
mars_pars_fin
```

Code

``` r
mars_pars_fin_wdb <- tune::select_best(mars_tuned_wdb, 
                                   metric = "sens")
mars_pars_fin_wdb
```

#### 6.1.6 Naive Bayes

Code

``` r
nbay_pars_fin <- tune::select_best(nbay_tuned, 
                                   metric = "sens")
nbay_pars_fin
```

Code

``` r
nbay_pars_fin_wdb <- tune::select_best(nbay_tuned_wdb, 
                                   metric = "sens")
nbay_pars_fin_wdb
```

#### 6.1.7 K Nearest Neighbor

Code

``` r
knn_pars_fin <- tune::select_best(knn_tuned, 
                                   metric = "sens")
knn_pars_fin
```

Code

``` r
knn_pars_fin_wdb <- tune::select_best(knn_tuned_wdb, 
                                   metric = "sens")
knn_pars_fin_wdb
```

#### 6.1.8 Decision Tree

Code

``` r
dt_pars_fin <- tune::select_best(dt_tuned, 
                                 metric = "sens")
dt_pars_fin
```

Code

``` r
dt_pars_fin_wdb <- tune::select_best(dt_tuned_wdb, 
                                 metric = "sens")
dt_pars_fin_wdb
```

#### 6.1.9 Random Forest

Code

``` r
rf_pars_fin <- tune::select_best(rf_tuned, 
                                 metric = "sens")
rf_pars_fin
```

Final values from the Bayesian optimisation of the primary scenario,
used in this article instead of re-running the tuning:

Code

``` r
rf_pars_fin <- tibble::tibble(mtry = 8L, trees = 164L, min_n = 3L)
rf_pars_fin
```

    # A tibble: 1 × 3
       mtry trees min_n
      <int> <int> <int>
    1     8   164     3

Code

``` r
rf_pars_fin_wdb <- tune::select_best(rf_tuned_wdb, 
                                     metric = "sens")
rf_pars_fin_wdb
```

#### 6.1.10 LightGBM

Code

``` r
lgbm_pars_fin <- tune::select_best(lgbm_tuned, 
                                   metric = "sens")
lgbm_pars_fin
```

Final values from the Bayesian optimisation of the primary scenario,
used in this article instead of re-running the tuning:

Code

``` r
lgbm_pars_fin <- tibble::tibble(mtry = 7L, trees = 614L, tree_depth = 5L,
                                learn_rate = 0.0921055317689482,
                                loss_reduction = 1e-10)
lgbm_pars_fin
```

    # A tibble: 1 × 5
       mtry trees tree_depth learn_rate loss_reduction
      <int> <int>      <int>      <dbl>          <dbl>
    1     7   614          5     0.0921   0.0000000001

Code

``` r
lgbm_pars_fin_wdb <- tune::select_best(lgbm_tuned_wdb, 
                                   metric = "sens")
lgbm_pars_fin_wdb
```

#### 6.1.11 XGBoost

Code

``` r
xgb_pars_fin <- tune::select_best(xgb_tuned, 
                                   metric = "sens")
xgb_pars_fin
```

Final values from the Bayesian optimisation of the primary scenario,
used in this article instead of re-running the tuning:

Code

``` r
xgb_pars_fin <- tibble::tibble(mtry = 9L, trees = 142L, tree_depth = 10L,
                                learn_rate = 0.218836033191595,
                                loss_reduction = 0.0068420063591356)
xgb_pars_fin
```

    # A tibble: 1 × 5
       mtry trees tree_depth learn_rate loss_reduction
      <int> <int>      <int>      <dbl>          <dbl>
    1     9   142         10      0.219        0.00684

Code

``` r
xgb_pars_fin_wdb <- tune::select_best(xgb_tuned_wdb, 
                                   metric = "sens")
xgb_pars_fin_wdb
```

#### 6.1.12 Multilayer Perceptron (Neural Network)

Code

``` r
mlp_pars_fin <- tune::select_best(mlp_tuned, 
                                   metric = "sens")
mlp_pars_fin
```

Code

``` r
mlp_pars_fin_wdb <- tune::select_best(mlp_tuned_wdb, 
                                   metric = "sens")
mlp_pars_fin_wdb
```

### 6.2 Finalize (assign values to tunable parameters) the workflow

#### 6.2.1 Maxnet

Code

``` r
maxnet_wflow_fin <- maxnet_wflow |>
    tune::finalize_workflow(maxnet_pars_fin)
maxnet_wflow_fin
```

Code

``` r
maxnet_wflow_fin_wdb <- maxnet_wflow_up |>
    tune::finalize_workflow(maxnet_pars_fin_wdb)
maxnet_wflow_fin_wdb
```

#### 6.2.2 Logistic Regresion

Code

``` r
lr_wflow_fin <- lr_wflow |>
    tune::finalize_workflow(lr_pars_fin)
lr_wflow_fin
```

Code

``` r
lr_wflow_fin_wdb <- lr_wflow_up |>
    tune::finalize_workflow(lr_pars_fin_wdb)
lr_wflow_fin_wdb
```

#### 6.2.3 Generalized Additive Model

Code

``` r
gam_wflow_fin <- gam_wflow |>
    tune::finalize_workflow(gam_pars_fin)
gam_wflow_fin
```

Code

``` r
gam_wflow_fin_wdb <- gam_wflow_up |>
    tune::finalize_workflow(gam_pars_fin_wdb)
gam_wflow_fin_wdb
```

#### 6.2.4 Logistic Regresion ElasticNet

Code

``` r
lre_wflow_fin <- rle_wflow |>
    tune::finalize_workflow(lre_pars_fin)
lre_wflow_fin
```

Code

``` r
lre_wflow_fin_wdb <- rle_wflow_up |>
    tune::finalize_workflow(lre_pars_fin_wdb)
lre_wflow_fin_wdb
```

#### 6.2.5 Multivariate Adaptative Regresion Splines (MARS)

Code

``` r
mars_wflow_fin <- mars_wflow |>
    tune::finalize_workflow(mars_pars_fin)
mars_wflow_fin
```

Code

``` r
mars_wflow_fin_wdb <- mars_wflow_up |>
    tune::finalize_workflow(mars_pars_fin_wdb)
mars_wflow_fin_wdb
```

#### 6.2.6 Naive Bayes

Code

``` r
nbay_wflow_fin <- nbay_wflow |>
    tune::finalize_workflow(nbay_pars_fin)
nbay_wflow_fin
```

Code

``` r
nbay_wflow_fin_wdb <- nbay_wflow_up |>
    tune::finalize_workflow(nbay_pars_fin_wdb)
nbay_wflow_fin_wdb
```

#### 6.2.7 K Nearest Neighbor

Code

``` r
knn_wflow_fin <- knn_wflow |>
    tune::finalize_workflow(knn_pars_fin)
knn_wflow_fin
```

Code

``` r
knn_wflow_fin_wdb <- knn_wflow_up |>
    tune::finalize_workflow(knn_pars_fin_wdb)
knn_wflow_fin_wdb
```

#### 6.2.8 Decision Tree

Code

``` r
dt_wflow_fin <- dt_wflow |>
    tune::finalize_workflow(dt_pars_fin)
dt_wflow_fin
```

Code

``` r
dt_wflow_fin_wdb <- dt_wflow_iw |>
    tune::finalize_workflow(dt_pars_fin_wdb)
dt_wflow_fin_wdb
```

#### 6.2.9 Random Forest

Code

``` r
rf_wflow_fin <- rf_wflow |>
    tune::finalize_workflow(rf_pars_fin)
rf_wflow_fin
```

    ══ Workflow ════════════════════════════════════════════════════════════════════
    Preprocessor: Recipe
    Model: rand_forest()

    ── Preprocessor ────────────────────────────────────────────────────────────────
    7 Recipe Steps

    • step_impute_knn()
    • step_normalize()
    • step_other()
    • step_novel()
    • step_dummy()
    • step_corr()
    • step_nzv()

    ── Model ───────────────────────────────────────────────────────────────────────
    Random Forest Model Specification (classification)

    Main Arguments:
      mtry = 8
      trees = 164
      min_n = 3

    Engine-Specific Arguments:
      importance = impurity

    Computational engine: ranger 

Code

``` r
rf_wflow_fin_wdb <- rf_wflow_iw |>
    tune::finalize_workflow(rf_pars_fin_wdb)
rf_wflow_fin_wdb
```

#### 6.2.10 LightGBM

Code

``` r
lgbm_wflow_fin <- lgbm_wflow |>
    tune::finalize_workflow(lgbm_pars_fin)
lgbm_wflow_fin
```

    ══ Workflow ════════════════════════════════════════════════════════════════════
    Preprocessor: Recipe
    Model: boost_tree()

    ── Preprocessor ────────────────────────────────────────────────────────────────
    7 Recipe Steps

    • step_impute_knn()
    • step_normalize()
    • step_other()
    • step_novel()
    • step_dummy()
    • step_corr()
    • step_nzv()

    ── Model ───────────────────────────────────────────────────────────────────────
    Boosted Tree Model Specification (classification)

    Main Arguments:
      mtry = 7
      trees = 614
      tree_depth = 5
      learn_rate = 0.0921055317689482
      loss_reduction = 1e-10

    Computational engine: lightgbm 

Code

``` r
lgbm_wflow_fin_wdb <- lgbm_wflow_up |>
    tune::finalize_workflow(lgbm_pars_fin_wdb)
lgbm_wflow_fin_wdb
```

#### 6.2.11 XGBoost

Code

``` r
xgb_wflow_fin <- xgb_wflow |>
    tune::finalize_workflow(xgb_pars_fin)
xgb_wflow_fin
```

    ══ Workflow ════════════════════════════════════════════════════════════════════
    Preprocessor: Recipe
    Model: boost_tree()

    ── Preprocessor ────────────────────────────────────────────────────────────────
    7 Recipe Steps

    • step_impute_knn()
    • step_normalize()
    • step_other()
    • step_novel()
    • step_dummy()
    • step_corr()
    • step_nzv()

    ── Model ───────────────────────────────────────────────────────────────────────
    Boosted Tree Model Specification (classification)

    Main Arguments:
      mtry = 9
      trees = 142
      tree_depth = 10
      learn_rate = 0.218836033191595
      loss_reduction = 0.0068420063591356

    Engine-Specific Arguments:
      nthread = 2

    Computational engine: xgboost 

Code

``` r
xgb_wflow_fin_wdb <- xgb_wflow_iw |>
    tune::finalize_workflow(xgb_pars_fin_wdb)
xgb_wflow_fin_wdb
```

#### 6.2.12 Multilayer Perceptron (Neural Network)

Code

``` r
mlp_wflow_fin <- mlp_wflow |>
    tune::finalize_workflow(mlp_pars_fin)
mlp_wflow_fin
```

Code

``` r
mlp_wflow_fin_wdb <- mlp_wflow_up |>
    tune::finalize_workflow(mlp_pars_fin_wdb)
mlp_wflow_fin_wdb
```

### 6.3 Train the final model

#### 6.3.1 MaxNet

Code

``` r
maxnet_fitted <- fit(maxnet_wflow_fin, train)
maxnet_fitted
```

Code

``` r
maxnet_fitted_wdb <- fit(maxnet_wflow_fin_wdb, train)
maxnet_fitted_wdb
```

#### 6.3.2 Logistic Regresion

Code

``` r
lr_fitted <- fit(lr_wflow_fin, train)
lr_fitted
```

Code

``` r
lr_fitted_wdb <- fit(lr_wflow_fin_wdb, train)
lr_fitted_wdb
```

#### 6.3.3 Logistic Regresion ElasticNet

Code

``` r
lre_fitted <- fit(lre_wflow_fin, train)
lre_fitted
```

Code

``` r
lre_fitted_wdb <- fit(lre_wflow_fin_wdb, train)
lre_fitted_wdb
```

#### 6.3.4 Generalized Additive Model

Code

``` r
gam_fitted <- fit(gam_wflow_fin, train)
gam_fitted
```

Code

``` r
gam_fitted_wdb <- fit(gam_wflow_fin_wdb, train)
gam_fitted_wdb
```

#### 6.3.5 Multivariate Adaptative Regresion Splines (MARS)

Code

``` r
mars_fitted <- fit(mars_wflow_fin, train)
mars_fitted
```

Code

``` r
mars_fitted_wdb <- fit(mars_wflow_fin_wdb, train)
mars_fitted_wdb
```

#### 6.3.6 Naive Bayes

Code

``` r
nbay_fitted <- fit(nbay_wflow_fin, train)
nbay_fitted
```

Code

``` r
nbay_fitted_wdb <- fit(nbay_wflow_fin_wdb, train)
nbay_fitted_wdb
```

#### 6.3.7 K Nearest Neighbor

Code

``` r
knn_fitted <- fit(knn_wflow_fin, train)
knn_fitted
```

Code

``` r
knn_fitted_wdb <- fit(knn_wflow_fin_wdb, train)
knn_fitted_wdb
```

#### 6.3.8 Decision Tree

Code

``` r
dt_fitted <- fit(dt_wflow_fin, train_iw)
dt_fitted
```

Code

``` r
dt_fitted_wdb <- fit(dt_wflow_fin_wdb, train_iw)
dt_fitted_wdb
```

#### 6.3.9 Random Forest

Code

``` r
rf_fitted <- fit(rf_wflow_fin, train_iw)
rf_fitted
```

    ══ Workflow [trained] ══════════════════════════════════════════════════════════
    Preprocessor: Recipe
    Model: rand_forest()

    ── Preprocessor ────────────────────────────────────────────────────────────────
    7 Recipe Steps

    • step_impute_knn()
    • step_normalize()
    • step_other()
    • step_novel()
    • step_dummy()
    • step_corr()
    • step_nzv()

    ── Model ───────────────────────────────────────────────────────────────────────
    Ranger result

    Call:
     ranger::ranger(x = maybe_data_frame(x), y = y, mtry = min_cols(~8L,      x), num.trees = ~164L, min.node.size = min_rows(~3L, x),      importance = ~"impurity", num.threads = 1, verbose = FALSE,      seed = sample.int(10^5, 1), probability = TRUE) 

    Type:                             Probability estimation 
    Number of trees:                  164 
    Sample size:                      1052 
    Number of independent variables:  9 
    Mtry:                             8 
    Target node size:                 3 
    Variable importance mode:         impurity 
    Splitrule:                        gini 
    OOB prediction error (Brier s.):  0.02597906 

Code

``` r
rf_fitted_wdb <- fit(rf_wflow_fin_wdb, train_iw)
rf_fitted_wdb
```

#### 6.3.10 LightGBM

Code

``` r
lgbm_fitted <- fit(lgbm_wflow_fin, train)
lgbm_fitted
```

    ══ Workflow [trained] ══════════════════════════════════════════════════════════
    Preprocessor: Recipe
    Model: boost_tree()

    ── Preprocessor ────────────────────────────────────────────────────────────────
    7 Recipe Steps

    • step_impute_knn()
    • step_normalize()
    • step_other()
    • step_novel()
    • step_dummy()
    • step_corr()
    • step_nzv()

    ── Model ───────────────────────────────────────────────────────────────────────
    LightGBM Model (614 trees)
    Objective: binary
    Fitted to dataset with 9 columns

Code

``` r
lgbm_fitted_wdb <- fit(lgbm_wflow_fin_wdb, train)
lgbm_fitted_wdb
```

#### 6.3.11 XGBoost

Code

``` r
xgb_fitted <- fit(xgb_wflow_fin, train_iw)
xgb_fitted
```

    ══ Workflow [trained] ══════════════════════════════════════════════════════════
    Preprocessor: Recipe
    Model: boost_tree()

    ── Preprocessor ────────────────────────────────────────────────────────────────
    7 Recipe Steps

    • step_impute_knn()
    • step_normalize()
    • step_other()
    • step_novel()
    • step_dummy()
    • step_corr()
    • step_nzv()

    ── Model ───────────────────────────────────────────────────────────────────────
    ##### xgb.Booster
    call:
      xgboost::xgb.train(params = list(eta = 0.218836033191595, max_depth = 10L, 
        gamma = 0.0068420063591356, colsample_bytree = 1, colsample_bynode = 1, 
        min_child_weight = 1, subsample = 1, nthread = 2, objective = "binary:logistic"), 
        data = x$data, nrounds = 142L, evals = x$watchlist, verbose = 0)
    # of features: 9 
    # of rounds:  142 
    callbacks:
       evaluation_log 
    evaluation_log:
      iter training_logloss
     <num>            <num>
         1      0.144601974
         2      0.116962678
       ---              ---
       141      0.005145452
       142      0.005123947

Code

``` r
xgb_fitted_wdb <- fit(xgb_wflow_fin_wdb, train_iw)
xgb_fitted_wdb
```

#### 6.3.12 Multilayer Perceptron (Neural Network)

Code

``` r
mlp_fitted <- fit(mlp_wflow_fin, train)
mlp_fitted
```

Code

``` r
mlp_fitted_wdb <- fit(mlp_wflow_fin_wdb, train)
mlp_fitted_wdb
```

### 6.4 Evaluate the model

#### 6.4.1 MaxNet

##### 6.4.1.1 Internal

Code

``` r
library(magrittr)


metrics_class(test = test,
              ml = maxnet_fitted,
              train = train,
              ml_title = "MaxNet",
              metrics_data = FALSE)
```

Code

``` r
library(magrittr)


metrics_class(test = test,
              metrics_data = FALSE,
              ml = maxnet_fitted_wdb,
              train = train,
              ml_title = "Logistic Regresion ElasticNet (WDB)")
```

##### 6.4.1.2 External 2025

Code

``` r
library(magrittr)




metrics_class(test = data_2025,
              metrics_data = FALSE,
              ml = maxnet_fitted,
              train = train,
              ml_title = "MaxNet 2017-2024 versus 2025")
```

Code

``` r
library(magrittr)


metrics_class(test =  data_2025,
              metrics_data = FALSE,
              ml = maxnet_fitted_wdb,
              train = train,
              ml_title = "MaxNet 2017-2024 (WDB) versus 2025")
```

#### 6.4.2 Logistic Regresion

##### 6.4.2.1 Internal

Code

``` r
library(magrittr)


metrics_class(test = test,
              metrics_data = FALSE,
              ml = lr_fitted,
              train = train,
              ml_title = "Logistic Regresion")
```

Code

``` r
library(magrittr)


metrics_class(test = test,
              metrics_data = FALSE,
              ml = lr_fitted_wdb,
              train = train,
              ml_title = "Logistic Regresion (WDB)")
```

##### 6.4.2.2 External 2025

Code

``` r
library(magrittr)




metrics_class(test = data_2025,
              metrics_data = FALSE,
              ml = lr_fitted,
              train = train,
              ml_title = "Logistic Regresion 2017-2024 versus 2025")
```

Code

``` r
library(magrittr)


metrics_class(test = data_2025,
              metrics_data = FALSE,
              ml = lr_fitted_wdb,
              train = train,
              ml_title = "Logistic Regresion 2017-2024 (WDB) versus 2025")
```

#### 6.4.3 Logistic Regresion ElasticNet

##### 6.4.3.1 Internal

Code

``` r
library(magrittr)


metrics_class(test = test,
              metrics_data = FALSE,
              ml = lre_fitted,
              train = train,
              ml_title = "Logistic Regresion ElasticNet")
```

Code

``` r
library(magrittr)


metrics_class(test = test,
              metrics_data = FALSE,
              ml = lre_fitted_wdb,
              train = train,
              ml_title = "Logistic Regresion ElasticNet (WDB)")
```

##### 6.4.3.2 External 2025

Code

``` r
library(magrittr)




metrics_class(test = data_2025,
              metrics_data = FALSE,
              ml = lre_fitted,
              train = train,
              ml_title = "LR ElasticNet 2017-2024 versus 2025")
```

Code

``` r
library(magrittr)


metrics_class(test = data_2025,
              metrics_data = FALSE,
              ml = lre_fitted_wdb,
              train = train,
              ml_title = "LR ElasticNet 2017-2024 (WDB) versus 2025")
```

#### 6.4.4 Generalized Additive Model

##### 6.4.4.1 Internal

Code

``` r
library(magrittr)


metrics_class(test = test,
              metrics_data = FALSE,
              ml = gam_fitted,
              train = train,
              ml_title = "Generalized Additive Model")
```

Code

``` r
library(magrittr)


metrics_class(test = test,
              metrics_data = FALSE,
              ml = gam_fitted_wdb,
              train = train,
              ml_title = " Generalized Additive Model (WDB)")
```

##### 6.4.4.2 External 2025

Code

``` r
library(magrittr)




metrics_class(test = data_2025,
              metrics_data = FALSE,
              ml = gam_fitted,
              train = train,
              ml_title = "Generalized Additive Model 2017-2024 versus 2025")
```

Code

``` r
library(magrittr)


metrics_class(test = data_2025,
              metrics_data = FALSE,
              ml = gam_fitted_wdb,
              train = train,
              ml_title = "Generalized Additive Model 2017-2024 (WDB) versus 2025")
```

#### 6.4.5 Multivariate Adaptative Regresion Splines (MARS)

##### 6.4.5.1 Internal

Code

``` r
library(magrittr)


metrics_class(test = test,
              metrics_data = FALSE,
              ml = mars_fitted,
              train = train,
              ml_title = "Multivariate Adaptative Regresion Splines (MARS)")
```

Code

``` r
library(magrittr)


metrics_class(test = test,
              metrics_data = FALSE,
              ml = mars_fitted_wdb,
              train = train,
              ml_title = "Multivariate Adaptative Regresion Splines (MARS) WDB")
```

##### 6.4.5.2 External 2025

Code

``` r
library(magrittr)




metrics_class(test = data_2025,
              metrics_data = FALSE,
              ml = mars_fitted,
              train = train,
              ml_title = "MARS 2017-2024 versus 2025")
```

Code

``` r
library(magrittr)


metrics_class(test = data_2025,
              metrics_data = FALSE,
              ml = mars_fitted_wdb,
              train = train,
              ml_title = "MARS 2017-2024 (WDB) versus 2025")
```

#### 6.4.6 Naive Bayes

##### 6.4.6.1 Internal

Code

``` r
library(magrittr)


metrics_class(test = test,
              metrics_data = FALSE,
              ml = nbay_fitted,
              train = train,
              ml_title = "Naive Bayes")
```

Code

``` r
library(magrittr)


metrics_class(test = test,
              metrics_data = FALSE,
              ml = nbay_fitted_wdb,
              train = train,
              ml_title = "Naive Bayes (wdb)")
```

##### 6.4.6.2 External 2025

Code

``` r
library(magrittr)




metrics_class(test = data_2025,
              metrics_data = FALSE,
              ml = nbay_fitted,
              train = train,
              ml_title = "Naive Bayes 2017-2024 versus 2025")
```

Code

``` r
library(magrittr)


metrics_class(test = data_2025,
              metrics_data = FALSE,
              ml = nbay_fitted_wdb,
              train = train,
              ml_title = "Naive Bayes 2017-2024 (WDB) versus 2025")
```

#### 6.4.7 K Nearest Neighbor

##### 6.4.7.1 Internal

Code

``` r
library(magrittr)


metrics_class(test = test,
              metrics_data = FALSE,
              ml = knn_fitted,
              train = train,
              ml_title = "K Nearest Neighbor")
```

Code

``` r
library(magrittr)


metrics_class(test = test,
              metrics_data = FALSE,
              ml = knn_fitted_wdb,
              train = train,
              ml_title = "K Nearest Neighbor (wdb)")
```

##### 6.4.7.2 External 2025

Code

``` r
library(magrittr)




metrics_class(test = data_2025,
              metrics_data = FALSE,
              ml = knn_fitted,
              train = train,
              ml_title = "K Nearest Neighbor 2017-2024 versus 2025")
```

Code

``` r
library(magrittr)


metrics_class(test = data_2025,
              metrics_data = FALSE,
              ml = knn_fitted_wdb,
              train = train,
              ml_title = "K Nearest Neighbor 2017-2024 (WDB) versus 2025")
```

#### 6.4.8 Decision Tree

##### 6.4.8.1 Internal

Code

``` r
library(magrittr)


metrics_class(test = test,
              metrics_data = FALSE,
              ml = dt_fitted,
              train = train_iw,
              ml_title = "Decision Tree")
```

Code

``` r
library(magrittr)


metrics_class(test = test,
              metrics_data = FALSE,
              ml = dt_fitted_wdb,
              train = train_iw,
              ml_title = "Decision Tree (wdb)")
```

##### 6.4.8.2 External 2025

Code

``` r
library(magrittr)




metrics_class(test = data_2025,
              metrics_data = FALSE,
              ml = dt_fitted,
              train = train,
              ml_title = "Decision Tree 2017-2024 versus 2025")
```

Code

``` r
library(magrittr)


metrics_class(test = data_2025,
              metrics_data = FALSE,
              ml = dt_fitted_wdb,
              train = train,
              ml_title = "Decision Tree 2017-2024 (WDB) versus 2025")
```

#### 6.4.9 Random Forest

##### 6.4.9.1 Internal

Code

``` r
library(magrittr)


metrics_class(test = test,
              metrics_data = FALSE,
              ml = rf_fitted,
              train = train_iw,
              ml_title = "Random_Forest")
```

| Random_Forest        |            |       |      |            |
|----------------------|------------|-------|------|------------|
| .metric              | .estimator | train | test | difference |
| accuracy             | binary     | 1.00  | 0.97 | 0.03       |
| kap                  | binary     | 1.00  | 0.73 | 0.27       |
| sens                 | binary     | 1.00  | 0.62 | 0.38       |
| spec                 | binary     | 1.00  | 1.00 | 0.00       |
| ppv                  | binary     | 1.00  | 0.91 | 0.09       |
| npv                  | binary     | 1.00  | 0.98 | 0.02       |
| mcc                  | binary     | 1.00  | 0.74 | 0.26       |
| j_index              | binary     | 1.00  | 0.62 | 0.38       |
| bal_accuracy         | binary     | 1.00  | 0.81 | 0.19       |
| detection_prevalence | binary     | 0.05  | 0.04 | 0.01       |
| precision            | binary     | 1.00  | 0.91 | 0.09       |
| recall               | binary     | 1.00  | 0.62 | 0.38       |
| f_meas               | binary     | 1.00  | 0.74 | 0.26       |
| auc                  | binary     | 1.00  | 0.95 | 0.05       |
| BCI                  | binary     | 0.14  | 0.88 | -0.74      |
| Brier Score          | binary     | 0.00  | 0.02 | -0.02      |
| AUC PR               | binary     | 1.00  | 0.87 | 0.13       |
| TSS                  | binary     | 1.00  | 0.62 | 0.38       |

Code

``` r
library(magrittr)


metrics_class(test = test,
              metrics_data = FALSE,
              ml = rf_fitted_wdb,
              train = train_iw,
              ml_title = "Random_Forest (wdb)")
```

##### 6.4.9.2 External 2025

Code

``` r
library(magrittr)




metrics_class(test = data_2025,
              metrics_data = FALSE,
              ml = rf_fitted,
              train = train,
              ml_title = "Random Forest 2017-2024 versus 2025")
```

| Random Forest 2017-2024 versus 2025 |            |       |      |            |
|-------------------------------------|------------|-------|------|------------|
| .metric                             | .estimator | train | test | difference |
| accuracy                            | binary     | 1.00  | 0.93 | 0.07       |
| kap                                 | binary     | 1.00  | 0.48 | 0.52       |
| sens                                | binary     | 1.00  | 0.64 | 0.36       |
| spec                                | binary     | 1.00  | 0.95 | 0.05       |
| ppv                                 | binary     | 1.00  | 0.43 | 0.57       |
| npv                                 | binary     | 1.00  | 0.98 | 0.02       |
| mcc                                 | binary     | 1.00  | 0.49 | 0.51       |
| j_index                             | binary     | 1.00  | 0.59 | 0.41       |
| bal_accuracy                        | binary     | 1.00  | 0.80 | 0.20       |
| detection_prevalence                | binary     | 0.05  | 0.08 | -0.03      |
| precision                           | binary     | 1.00  | 0.43 | 0.57       |
| recall                              | binary     | 1.00  | 0.64 | 0.36       |
| f_meas                              | binary     | 1.00  | 0.51 | 0.49       |
| auc                                 | binary     | 1.00  | 0.94 | 0.06       |
| BCI                                 | binary     | 0.14  | 0.82 | -0.68      |
| Brier Score                         | binary     | 0.00  | 0.05 | -0.05      |
| AUC PR                              | binary     | 1.00  | 0.48 | 0.52       |
| TSS                                 | binary     | 1.00  | 0.59 | 0.41       |

Code

``` r
library(magrittr)


metrics_class(test = data_2025,
              metrics_data = FALSE,
              ml = rf_fitted_wdb,
              train = train,
              ml_title = "Random Forest 2017-2024 (WDB) versus 2025")
```

#### 6.4.10 LightGBM

##### 6.4.10.1 Internal

Code

``` r
library(magrittr)


metrics_class(test = test,
              metrics_data = FALSE,
              ml = lgbm_fitted,
              train = train,
              ml_title = "LigthGBM")
```

| LigthGBM             |            |       |       |            |
|----------------------|------------|-------|-------|------------|
| .metric              | .estimator | train | test  | difference |
| accuracy             | binary     | 1.00  | 0.98  | 0.02       |
| kap                  | binary     | 1.00  | 0.82  | 0.18       |
| sens                 | binary     | 1.00  | 0.75  | 0.25       |
| spec                 | binary     | 1.00  | 1.00  | 0.00       |
| ppv                  | binary     | 1.00  | 0.92  | 0.08       |
| npv                  | binary     | 1.00  | 0.98  | 0.02       |
| mcc                  | binary     | 1.00  | 0.82  | 0.18       |
| j_index              | binary     | 1.00  | 0.75  | 0.25       |
| bal_accuracy         | binary     | 1.00  | 0.87  | 0.13       |
| detection_prevalence | binary     | 0.05  | 0.05  | 0.00       |
| precision            | binary     | 1.00  | 0.92  | 0.08       |
| recall               | binary     | 1.00  | 0.75  | 0.25       |
| f_meas               | binary     | 1.00  | 0.83  | 0.17       |
| auc                  | binary     | 1.00  | 0.97  | 0.03       |
| BCI                  | binary     | NA    | -0.40 | NA         |
| Brier Score          | binary     | 0.00  | 0.02  | -0.02      |
| AUC PR               | binary     | 1.00  | 0.82  | 0.18       |
| TSS                  | binary     | 1.00  | 0.75  | 0.25       |

Code

``` r
library(magrittr)


metrics_class(test = test,
              metrics_data = FALSE,
              ml = lgbm_fitted_wdb,
              train = train,
              ml_title = "LigthGBM (wdb)")
```

##### 6.4.10.2 External 2025

Code

``` r
library(magrittr)




metrics_class(test = data_2025,
              metrics_data = FALSE,
              ml = lgbm_fitted,
              train = train,
              ml_title = "LigthGBM 2017-2024 versus 2025")
```

| LigthGBM 2017-2024 versus 2025 |            |       |      |            |
|--------------------------------|------------|-------|------|------------|
| .metric                        | .estimator | train | test | difference |
| accuracy                       | binary     | 1.00  | 0.93 | 0.07       |
| kap                            | binary     | 1.00  | 0.40 | 0.60       |
| sens                           | binary     | 1.00  | 0.50 | 0.50       |
| spec                           | binary     | 1.00  | 0.95 | 0.05       |
| ppv                            | binary     | 1.00  | 0.39 | 0.61       |
| npv                            | binary     | 1.00  | 0.97 | 0.03       |
| mcc                            | binary     | 1.00  | 0.40 | 0.60       |
| j_index                        | binary     | 1.00  | 0.45 | 0.55       |
| bal_accuracy                   | binary     | 1.00  | 0.73 | 0.27       |
| detection_prevalence           | binary     | 0.05  | 0.07 | -0.02      |
| precision                      | binary     | 1.00  | 0.39 | 0.61       |
| recall                         | binary     | 1.00  | 0.50 | 0.50       |
| f_meas                         | binary     | 1.00  | 0.44 | 0.56       |
| auc                            | binary     | 1.00  | 0.94 | 0.06       |
| BCI                            | binary     | NA    | 0.20 | NA         |
| Brier Score                    | binary     | 0.00  | 0.06 | -0.06      |
| AUC PR                         | binary     | 1.00  | 0.36 | 0.64       |
| TSS                            | binary     | 1.00  | 0.45 | 0.55       |

Code

``` r
library(magrittr)


metrics_class(test = data_2025,
              metrics_data = FALSE,
              ml = lgbm_fitted_wdb,
              train = train,
              ml_title = "LigthGBM 2017-2024 (WDB) versus 2025")
```

#### 6.4.11 XGBoost

##### 6.4.11.1 Internal

Code

``` r
library(magrittr)


metrics_class(test = test,
              metrics_data = FALSE,
              ml = xgb_fitted,
              train = train_iw,
              ml_title = "XGBoost")
```

| XGBoost              |            |       |      |            |
|----------------------|------------|-------|------|------------|
| .metric              | .estimator | train | test | difference |
| accuracy             | binary     | 1.00  | 0.98 | 0.02       |
| kap                  | binary     | 1.00  | 0.83 | 0.17       |
| sens                 | binary     | 1.00  | 0.81 | 0.19       |
| spec                 | binary     | 1.00  | 0.99 | 0.01       |
| ppv                  | binary     | 1.00  | 0.87 | 0.13       |
| npv                  | binary     | 1.00  | 0.99 | 0.01       |
| mcc                  | binary     | 1.00  | 0.83 | 0.17       |
| j_index              | binary     | 1.00  | 0.80 | 0.20       |
| bal_accuracy         | binary     | 1.00  | 0.90 | 0.10       |
| detection_prevalence | binary     | 0.05  | 0.06 | 0.00       |
| precision            | binary     | 1.00  | 0.87 | 0.13       |
| recall               | binary     | 1.00  | 0.81 | 0.19       |
| f_meas               | binary     | 1.00  | 0.84 | 0.16       |
| auc                  | binary     | 1.00  | 0.98 | 0.02       |
| BCI                  | binary     | 1.00  | 0.90 | 0.10       |
| Brier Score          | binary     | 0.00  | 0.02 | -0.02      |
| AUC PR               | binary     | 1.00  | 0.75 | 0.25       |
| TSS                  | binary     | 1.00  | 0.80 | 0.20       |

Code

``` r
library(magrittr)


metrics_class(test = test,
              metrics_data = FALSE,
              ml = xgb_fitted_wdb,
              train = train_iw,
              ml_title = "XGBoost (wdb)")
```

##### 6.4.11.2 External 2025

Code

``` r
library(magrittr)




metrics_class(test = data_2025,
              metrics_data = FALSE,
              ml = xgb_fitted,
              train = train,
              ml_title = "XGBoost 2017-2024 versus 2025")
```

| XGBoost 2017-2024 versus 2025 |            |       |      |            |
|-------------------------------|------------|-------|------|------------|
| .metric                       | .estimator | train | test | difference |
| accuracy                      | binary     | 1.00  | 0.91 | 0.09       |
| kap                           | binary     | 1.00  | 0.35 | 0.65       |
| sens                          | binary     | 1.00  | 0.57 | 0.43       |
| spec                          | binary     | 1.00  | 0.93 | 0.07       |
| ppv                           | binary     | 1.00  | 0.31 | 0.69       |
| npv                           | binary     | 1.00  | 0.97 | 0.03       |
| mcc                           | binary     | 1.00  | 0.37 | 0.63       |
| j_index                       | binary     | 1.00  | 0.50 | 0.50       |
| bal_accuracy                  | binary     | 1.00  | 0.75 | 0.25       |
| detection_prevalence          | binary     | 0.05  | 0.10 | -0.05      |
| precision                     | binary     | 1.00  | 0.31 | 0.69       |
| recall                        | binary     | 1.00  | 0.57 | 0.43       |
| f_meas                        | binary     | 1.00  | 0.40 | 0.60       |
| auc                           | binary     | 1.00  | 0.93 | 0.07       |
| BCI                           | binary     | 1.00  | 0.79 | 0.21       |
| Brier Score                   | binary     | 0.00  | 0.06 | -0.06      |
| AUC PR                        | binary     | 1.00  | 0.34 | 0.66       |
| TSS                           | binary     | 1.00  | 0.50 | 0.50       |

Code

``` r
library(magrittr)


metrics_class(test = data_2025,
              metrics_data = FALSE,
              ml = xgb_fitted_wdb,
              train = train,
              ml_title = "XGBoost 2017-2024 (WDB) versus 2025")
```

#### 6.4.12 Multilayer Perceptron (Neural Network)

##### 6.4.12.1 Internal

Code

``` r
library(magrittr)


metrics_class(test = test,
              metrics_data = FALSE,
              ml = mlp_fitted,
              train = train,
              ml_title = "Multilayer Perceptron (Neural Network)")
```

Code

``` r
library(magrittr)


metrics_class(test = test,
              metrics_data = FALSE,
              ml = mlp_fitted_wdb,
              train = train,
              ml_title = "Multilayer Perceptron (Neural Network) (WDB)")
```

##### 6.4.12.2 External 2025

Code

``` r
library(magrittr)
metrics_class(test = data_2025,
              metrics_data = FALSE,
              ml = mlp_fitted,
              train = train,
              ml_title = "Neural Network 2017-2024 versus 2025")
```

Code

``` r
library(magrittr)


metrics_class(test = data_2025,
              metrics_data = FALSE,
              ml = mlp_fitted_wdb,
              train = train,
              ml_title = "Neural Network 2017-2024 (WDB) versus 2025")
```

### 6.5 Stop the parallelization

Code

``` r
parallel::stopCluster(cl)
```

## 7 Youden thresholds and fold metrics (out-of-fold)

Code

``` r
# Umbral de Youden por modelo con las predicciones fuera de muestra de la CV
# (nunca con 2025). Se calcula aqui porque los objetos *_tuned no se guardan.
youden_threshold <- function(tuned, pars_fin = NULL, pos = "presence", n_grid = 501) {
  preds <- if (is.null(pars_fin)) tune::collect_predictions(tuned) else
    tune::collect_predictions(tuned, parameters = pars_fin)
  prob <- preds[[paste0(".pred_", pos)]]
  y    <- as.integer(as.character(preds$class) == pos)
  grid <- unique(stats::quantile(prob, probs = seq(0, 1, length.out = n_grid), names = FALSE))
  j <- vapply(grid, function(th) {
    pred <- prob >= th
    mean(pred[y == 1]) + mean(!pred[y == 0]) - 1
  }, numeric(1))
  stats::median(grid[j >= max(j) - 1e-9])
}

metricas_cv_fold <- function(tuned, pars_fin = NULL, ml_title, threshold = NULL, pos = "presence") {
  preds <- if (is.null(pars_fin)) tune::collect_predictions(tuned) else
    tune::collect_predictions(tuned, parameters = pars_fin)
  id_cols <- intersect(c("id", "id2"), names(preds))
  preds |>
    dplyr::group_by(dplyr::across(dplyr::all_of(id_cols))) |>
    dplyr::group_modify(~ {
      prob <- .x[[paste0(".pred_", pos)]]
      y    <- as.character(.x$class) == pos
      auc  <- yardstick::roc_auc_vec(.x$class, prob, event_level = "first")
      s05  <- mean(prob[y] >= 0.5); e05 <- mean(prob[!y] < 0.5)
      out  <- tibble::tibble(.metric = c("auc", "sens_0.5", "spec_0.5", "TSS_0.5"),
                             .estimate = c(auc, s05, e05, s05 + e05 - 1))
      if (!is.null(threshold)) {
        sy <- mean(prob[y] >= threshold); ey <- mean(prob[!y] < threshold)
        out <- dplyr::bind_rows(out, tibble::tibble(
          .metric = c("sens_youden", "spec_youden", "TSS_youden"),
          .estimate = c(sy, ey, sy + ey - 1)))
      }
      out
    }) |>
    dplyr::ungroup() |>
    dplyr::mutate(modelo = ml_title, umbral = if (is.null(threshold)) NA_real_ else threshold)
}

tuned_models <- list(
  "MaxNet"                    = list(tuned = maxnet_tuned, pars = maxnet_pars_fin),
  "MaxNet (wdb)"              = list(tuned = maxnet_tuned_wdb, pars = maxnet_pars_fin_wdb),
  "Logistic Regression"       = list(tuned = lr_tuned, pars = NULL),
  "Logistic Regression (wdb)" = list(tuned = lr_tuned_wdb, pars = NULL),
  "LRE"                       = list(tuned = lre_tuned, pars = lre_pars_fin),
  "LRE (wdb)"                 = list(tuned = lre_tuned_wdb, pars = lre_pars_fin_wdb),
  "GAM"                       = list(tuned = gam_tuned, pars = gam_pars_fin),
  "GAM (wdb)"                 = list(tuned = gam_tuned_wdb, pars = gam_pars_fin_wdb),
  "MARS"                      = list(tuned = mars_tuned, pars = mars_pars_fin),
  "MARS (wdb)"                = list(tuned = mars_tuned_wdb, pars = mars_pars_fin_wdb),
  "Naive Bayes"               = list(tuned = nbay_tuned, pars = nbay_pars_fin),
  "Naive Bayes (wdb)"         = list(tuned = nbay_tuned_wdb, pars = nbay_pars_fin_wdb),
  "KNN"                       = list(tuned = knn_tuned, pars = knn_pars_fin),
  "KNN (wdb)"                 = list(tuned = knn_tuned_wdb, pars = knn_pars_fin_wdb),
  "Decision Tree"             = list(tuned = dt_tuned, pars = dt_pars_fin),
  "Decision Tree (wdb)"       = list(tuned = dt_tuned_wdb, pars = dt_pars_fin_wdb),
  "Random Forest"             = list(tuned = rf_tuned, pars = rf_pars_fin),
  "Random Forest (wdb)"       = list(tuned = rf_tuned_wdb, pars = rf_pars_fin_wdb),
  "LightGBM"                  = list(tuned = lgbm_tuned, pars = lgbm_pars_fin),
  "LightGBM (wdb)"            = list(tuned = lgbm_tuned_wdb, pars = lgbm_pars_fin_wdb),
  "XGBoost"                   = list(tuned = xgb_tuned, pars = xgb_pars_fin),
  "XGBoost (wdb)"             = list(tuned = xgb_tuned_wdb, pars = xgb_pars_fin_wdb),
  "MLP"                       = list(tuned = mlp_tuned, pars = mlp_pars_fin),
  "MLP (wdb)"                 = list(tuned = mlp_tuned_wdb, pars = mlp_pars_fin_wdb)
)

# Un modelo que falle no detiene al resto (queda NA)
umbrales <- purrr::map_dbl(tuned_models, function(x)
  tryCatch(youden_threshold(x$tuned, x$pars), error = function(e) NA_real_))
umbrales

metricas_cv_long <- purrr::imap_dfr(tuned_models, function(x, nombre)
  tryCatch(metricas_cv_fold(x$tuned, x$pars, nombre,
                            threshold = if (is.na(umbrales[[nombre]])) NULL else umbrales[[nombre]]),
           error = function(e) NULL))
```

Code

``` r
ensemble_models <- list(
  "MaxNet"                     = list(wflow = maxnet_wflow_fin,     data = train),
  "MaxNet (wdb)"                = list(wflow = maxnet_wflow_fin_wdb, data = train),
  "Logistic Regression"         = list(wflow = lr_wflow,             data = train),
  "Logistic Regression (wdb)"   = list(wflow = lr_wflow_up,          data = train),
  "LRE"                         = list(wflow = lre_wflow_fin,        data = train),
  "LRE (wdb)"                   = list(wflow = lre_wflow_fin_wdb,    data = train),
  "GAM"                         = list(wflow = gam_wflow_fin,        data = train),
  "GAM (wdb)"                   = list(wflow = gam_wflow_fin_wdb,    data = train),
  "MARS"                        = list(wflow = mars_wflow_fin,       data = train),
  "MARS (wdb)"                  = list(wflow = mars_wflow_fin_wdb,   data = train),
  "Naive Bayes"                 = list(wflow = nbay_wflow_fin,       data = train),
  "Naive Bayes (wdb)"           = list(wflow = nbay_wflow_fin_wdb,   data = train),
  "KNN"                         = list(wflow = knn_wflow_fin,        data = train),
  "KNN (wdb)"                   = list(wflow = knn_wflow_fin_wdb,    data = train),
  "Decision Tree"               = list(wflow = dt_wflow_fin,         data = train),
  "Decision Tree (wdb)"         = list(wflow = dt_wflow_fin_wdb,     data = train_iw),
  "Random Forest"               = list(wflow = rf_wflow_fin,         data = train),
  "Random Forest (wdb)"         = list(wflow = rf_wflow_fin_wdb,     data = train_iw),
  "LightGBM"                    = list(wflow = lgbm_wflow_fin,       data = train),
  "LightGBM (wdb)"              = list(wflow = lgbm_wflow_fin_wdb,   data = train),
  "XGBoost"                     = list(wflow = xgb_wflow_fin,        data = train),
  "XGBoost (wdb)"               = list(wflow = xgb_wflow_fin_wdb,    data = train_iw),
  "MLP"                         = list(wflow = mlp_wflow_fin,        data = train),
  "MLP (wdb)"                   = list(wflow = mlp_wflow_fin_wdb,    data = train)
)
```

## 8 Consensus of the three algorithms

The surface of the risk map is the mean of the probabilities of random
forest, LightGBM and XGBoost. Here it is computed for the test and the
2025 external data and compared with each algorithm through the area
under the ROC curve (AUC).

Code

``` r
prob_models <- function(new_data) {
  p <- list(`Random Forest` = rf_fitted,
            LightGBM        = lgbm_fitted,
            XGBoost         = xgb_fitted) |>
    purrr::map(\(m) predict(m, new_data = new_data, type = "prob")$.pred_presence)
  p$Consensus <- (p[[1]] + p[[2]] + p[[3]]) / 3
  p
}

auc_table <- function(new_data) {
  obs <- as.numeric(new_data$class == "presence")
  p   <- prob_models(new_data)
  tibble::tibble(model = names(p),
                 AUC   = purrr::map_dbl(p, \(x) Metrics::auc(obs, x)))
}

dplyr::left_join(
  auc_table(test) |> dplyr::rename(`AUC test` = AUC),
  auc_table(data_2025) |> dplyr::rename(`AUC 2025` = AUC),
  by = "model"
) |>
  dplyr::mutate(dplyr::across(where(is.numeric), \(x) round(x, 3))) |>
  knitr::kable()
```

| model         | AUC test | AUC 2025 |
|:--------------|---------:|---------:|
| Random Forest |    0.950 |    0.940 |
| LightGBM      |    0.973 |    0.944 |
| XGBoost       |    0.978 |    0.933 |
| Consensus     |    0.969 |    0.947 |

### 8.1 Taylor diagram

`taylor_stats()` and `plot_taylor()` place each model by its correlation
with the observed class (angle), the normalised standard deviation of
its predictions (radius) and the centred RMS difference (distance to the
reference). The diagram is descriptive and is not used to select models.

Code

``` r
d_taylor <- function(new_data) {
  obs <- as.numeric(new_data$class == "presence")
  p   <- prob_models(new_data)
  purrr::imap(p, \(x, nm) tibble::tibble(model = nm, obs = obs, pred = x)) |>
    dplyr::bind_rows()
}

dengueriskcdmx::plot_taylor(dengueriskcdmx::taylor_stats(d_taylor(data_2025)))
```

![](data:image/png;base64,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cqzL78mPP/5ojz32mN17770u+HbRRRfltynLEUAAAQQQQAABBBBAAAEEEEh5gYKjESl/eVwAAicEFICrVq2aW7B3794TK4Lm/PIKFSoELWVWxRYUYGvevLk1btw4D0jfvn3dskmTJuVZF2qBCjcoWFerVi37z//8zxwZdaG2ZxkCCCCAAAIIIIAAAggggAACqSxAF9RUvnuce8QCNWvWNI1lpkCbgj+5mx8jzo8Fl3t9pj4vrHiFL2qhIg3htBIlStivf/1r69+/v5UuXdqOHj0azm5sgwACCCCAAAIIIIAAAggggEBKCpABl5K3jZOOVkABOLWNGzeGPMSGDRvc8latWoVcn6kLfWCysLHztJ3vxluQlbIRL7vsMhd8K2g71iGAAAIIIIAAAggggAACCCCQDgIE4NLhLnINYQv06tXLbfv555/n2Wf9+vWmrpblypWzli1b5lmfyQt++OEHd/n5BeCCCy9QwCKT3ylcOwIIIIAAAggggAACCCCAQCgBAnChVFiWtgLnnXeeGwduypQptmjRosB1akwyVfFUU5XPk08+ObCOGSvUQ0UVfKOAhZfgEQEEEEAAAQQQQAABBBBAAIGfBBgDjndCRgkosHbzzTfbiBEj7J577nFjkNWpU8cmT55s8+bNswYNGtj111+fUSbhXKzvuuuLVOTexy9X19KyZcvmXs1zBBBAAAEEEEAAAQQQQAABBDJagABcRt/+zLz4gQMHWtWqVV0Q7p133gkgdO/e3YYOHerWBRYy4wRq1KjhHn2gLTeLXx7cFTX3NjxHAAEEEEAAAQQQQAABBBBAIFMFCMBl6p3P8Ovu16+fadq8ebNt377dGjZsaNWrV89wlfwv31eMza94hV/eunXr/A/CGgQQQAABBBBAAAEEEEAAAQQyVIAAXIbeeC77J4F69eqZJlrBAs2bN7e6devaypUrbe3atdakSZMcO3zxxRfueYcOHXIs50l0Aqomu2LFClNBi7Zt28aUlblr1y5TgZHdu3db/fr1rVGjRlamTJnoToy9EEAAAQQQQAABBBBAAAEEohIgABcVGzshkFkCGtvtqquusieffNIVq3jooYdMy9QWL15skyZNcoUaVMAiuG3dutXWrFnjKsueeuqpwauYz0fglVdesddee80F3/wmWVlZ9sgjj5jvCuyXF/S4Y8cOe+655+zjjz+24CIZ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)

### 8.2 Risk-map surface

The surface is the mean of these three algorithms predicted over the
predictors of the whole study area (about 500 m grid). The predictor
layers are large and are not distributed with the package; the resulting
surface is.

Code

``` r
terra::plot(dengueriskcdmx::ae_raster("aedes"),
            main = "Probability of Aedes aegypti presence (consensus)")
```

![](data:image/png;base64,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AnQAlbyBqR4CCCCAAAIIIIAAAggggAACCCBABxDHAAIIIIAAAggggAACCCCAAAIIIFByATqASt7AVA8BBBBAAAEEEEAAAQQQQAABBBCgA4hjAAEEEEAAAQQQQAABBBBAAAEEECi5AB1AJW9gqocAAggggAACCCCAAAIIIIAAAgjQAcQxgAACCCCAAAIIIIAAAggggAACCJRcgA6gkjcw1UMAAQQQQAABBBBAAAEEEEAAAQToAOIYQAABBBBAAAEEEEAAAQQQQAABBEouQAdQyRuY6iGAAAIIIIAAAggggAACCCCAAAL9y0rw/vvvy/XXX1+3ep2dndKvXz8ZMGCAzDfffLLgggvK0ksvLWuttZbMO++8dfdv1QhPP/20PProo1XFW3zxxeXggw+uCmuVF67L+/bbb8stt9wSq+4pp5zit3/4jbRx08YLp83zuMCXX34pDz/8sPztb3/z/7366quy5JJLysorr+z/W3vtteXb3/52fMcGQl544QV58MEHYymsuuqqsvvuu8fCixLw1ltvya233hor7qmnnip6rmNDoCwCnH/L0pLUo5kC99xzjxxwwAGVLG+44Qb53//938prniCAgF3gtNNOkyuvvNJ/c5555pEJEybICiusYI9MKAItLtDhma3Fy9ir4k2cOFFGjhzZq311p2HDhslhhx0mxxxzjGjHSdG2iy66SLRzI7ytv/76oi6tuLku75NPPilbbLFFrOqzZ8/2O//Cb6SNmzZeOO3g+axZs+TSSy+VzTff3FquIF7ZHydPnux37kyZMiWxqmqk1nlu2slz7733xpLUz/17771X2M7fxx9/XLbaaqtYvebMmSP9+5e2vz9WXwKKL1DvHNnI+bf4OtQAgewCX3zxheiPHO+8846/8/Dhw/3nAwcOzJ4YeyDQZgJ6nbrKKqtI8LV5u+22k7Fjx7aZAtUtiwA/CSe05LRp0+Tiiy+WddZZR15++eWEWAQjkF1AOx70IuyMM86QGTNmZE+gJHt0dXXJHnvsIbU6f7Sq6667bq41/ve//y0PPPCANU393N91113W9whEAIHmCHCObI4zubSXwFlnnVXp/NGaH3TQQULnT3sdA9S29wIrrbSSbL311pUExo0bJzqijg2BIgrQAVSn1fTL4pZbbimTJk2qE5O3Eagt8Morr/h/PHT0yZtvvlk7chu8+5e//CXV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1oge+yKAAAIIIIAAAggggAACCCCAAAIFEKADqACNRBERQAABBBBAAAEEEEAAAQQQQACBRgS4BawRPfZFoAkCWVaxyLICTacMipW+R2bFwvIIyFKuPPJLm4ZtRSndtxVWxkpbhyzxylCvMtQhS5s1M26Wz2na81LaeLXqmaVctdLhvfwF8mjftKUq63GQZGirb5a4aV3ziGcrax7pkgYCCCCAQP4CdADlb0qKCCCAAAIIIIAAAggggEBpBOZ6ndLV06809aEiCLSrALeAtWvLU28EEEAAAQQQQAABBBBAAAEEEGgbAUYAtU1TU1EEEEAAAQQQQAABBBBAAIEkgUmTJslrr70mAwcOlE033VS+9rWvJUVNFd7T0yNTpkzx0+zu7pZVV11VVlppJenfv/7X8M8++0xeeOEFeffdd2XNNdeU1VdfXTo7Gb+RCp5IiQL1j7zEXXkDAQQQQAABBBBAAAEEEEAAgWILaKfPmDFj5PHHH69UpKOjQ0aOHCn33HOPLLXUUpXwtE+eeeYZP03txAlvq6yyilxzzTWy1VZbhYOrnl9yySVy/vnny/Tp0yvhQ4cOlTPOOEOOP/74ShhPEMgqQAdQVjHiI4AAAggggAACCCCAAAIIlELg7bfflq233lree+89GTFihOy0007ieZ48+OCDMn78eBk1apQ8/PDDsuKKK6au7/PPPy9bbLGFdHV1yXLLLSe77babzDPPPPLAAw/Iq6++6uf3pz/9yX+MJqqdPOedd55oB9SOO+4oa621lmh6f/zjH+WEE06QTz75RC644ILobrxGIJUAHUCpmIiEQPkEGl3xK2nVj6RVSlpRkBWlWrFVWqdMtlXishwzSZ+FpM9O69SckiCQTsB2LCcd9+lSJFYgkMXRFtfWNkHaaR5taep+jaabJm/iINBsgWOOOcbv/NHRPuPGjavc9qWdLNoB8/TTT8uxxx4rv//971MX7aCDDvI7fzbffHMZO3asDB482N/3nHPOkb322kt++9vfyv777y9vvvmm3zEUJKyjhbTzR7dbbrlF9t133+AtueOOO+SAAw6QCy+8UHbddVd/dFLlTZ4gkFKAmwhTQhENAQQQQAABBBBAAAEEEECgPAJ669f999/vV0hvuQrP+TNs2DD51a9+5b/30EMPyT//+c9UFf/000/9uXs0snbWBJ0/+lpHAV122WX61O900jmHwpve+qWbzj8U7vzRsL333tsfSaTPr776an1gQyCzAB1AmcnYAQEEEEAAAQQQQAABBBBAoOgCOuJHb/daYoklrLdj6aTN66yzjh/nl7/8Zarqfvzxx5V4mm50W3rppaVfv35+sE7wHGxaDh0tpNt+++0XBFc9aieQbnfeeafoJNFsCGQVoAMoqxjxEUAAAQQQQAABBBBAAIE2EpjrdUqX178p/7wmuupEzbrphMxJK2zp/EC6/e1vf/Mf6/2ncwUts8wyfrQnnngiFl3z1BXBBgwYIHqLWLDpamE6eki3bbbZJgiuegzKMmvWLHnxxRer3uMFAmkE6ABKo0QcBBBAAAEEEEAAAQQQQACBUgn8/e9/9+szfPjwxHottNBC/nvaQZN2O/jgg/2oJ554YtXKYi+//LLo/EC67bnnnjJkyBD/uf4XlEWfJ5Vn/vnn95eo1zhZyqPx2RBQASaB5jhAoEQCjU7amLS/jShpIsikcFsatrA8ymBLlzAEsgrkMeGzLU/bMd7o58aWT1nC8BKxGSS1b18fS32df5JLK4Rnaccs5W3UPEu5ssS1lcu2vy2e1j/LRPy2uFkMidu+AsEy60kdLiqz4IIL+kBZbrnSlbxWWmklfxl4HV20+OKL+x03b731lvTv318uvvhif0WvsHxQFn1fl3xP2nSeog8++IBbwJKACK8pwAigmjy8iQACCCCAAAIIIIAAAgggUEaBoFMnGOVjq2PQATRjxgzb24lhCyywQGWEz/vvv++v+KXz/OitX1OnTpWgwydIICiL5qdLwCdtQXm+/PLLpCiEI5AoQAdQIg1vIIAAAggggAACCCCAAAIIlFVg0KBBdaumnTa6Jc0RFE1AO4r22Wcf2WGHHUQ7aXTy6DfeeMPvALrtttv8lcZ0BNA3vvGNypw/mkaasmi8oDzBRNIaxoZAWgFuAUsrRTwEEEAAAQQQQAABBBBAoI0Eurq6/Nq+/9Ln4vU0p+JzZ/0nI1163XZrlt4CpbdV5bHpKl1vv/22PyInKT0draNbrduywvtec801cscdd/gdOn/5y19klVVWqbytk0Nvu+22ssYaa8jzzz8v5557bmVZ+GDFsCC/yk6RJ8H7acsT2Z2XbS5AB1CbHwBUHwEEEEAAAQQQQAABBBCwCbz66qt+8LM3v2N722nYYYcdlpj+n//8Z9lss80S30/7RppOl6DDRW/pSrPpEu26fe9736vq/An2XWSRReSUU06RH/7wh3LTTTfFOoDmzp0rn3/+eeX2sWC/4DFreYL9eERABegA4jhAAAEEEEAAAQQQQAABBBCICSy11FKiExcvtuYQmW/hAbH3XQS8+dSn0j27R7bffnsZPHhwLAudA2ettdaKhfcmIOgA+uijjxJ3D94Lj+RJjGzeePPNN/23a5VxvfXW8+Posu/6T0c1BWXRNzTP8AphfmTzn84TNGfOHP9l2vIE+/KIgArQAcRxgEAbCNhW3XBVbRd5Ja0Q4qoOjaZrW40ky4pSjeZfhv1thkn1agVb2zGa9FmwxU2qG+EIqIDtmEk6vpLCG5G05a/p2fJKittI/ln3tZXBVtas6RI/m0Ba87TxsuWeHNt2fCTFbnbZksrRl+ELL7ywn/3a+y8jy235n+euy3PrTk/Llx/Oluuuu06WXnppp9mtttpqfvp/+tOfpKenxzrPz9ixY/04G2+8caqyaKfZxx9/7M/7k7SDdvroph1cwa1cOhH1oosuKh9++KGMGzfOX0Esun9QloEDB8o666wTfZvXCNQVYBLoukREQAABBBBAAAEEEEAAAQQQKJvAvvvu63fA6LLqjz76aKx6Ok/Pa6+95ofvvPPOsfdtAeuuu64frHMYBXMoRePde++9fpCOEgpPLn3kkUf64bfffnt0F/+1zi2km46O0tXE2BDIKkAHUFYx4iOAAAIIIIAAAggggAACCBReQG+zCuYa0sfg9i2tmHYK7b///n4dR48eLUHHTlDpG2+8UY499lg5++yzgyD/8YQTTvAngNb5k/baa6/KLVv6pq7g9bOf/UxuvfVWP+5pp53mPwb/HXHEEf6ooKeeesqfIDoI18errrpKHnjgAT/o5JNPDr/FcwRSC3ALWGoqIiKAAAIIIIAAAggggAACCJRJ4LjjjpP77rtPpkyZImuvvbZss802Ms8884jeFqYTLuvcPLqUe3T7/e9/L/fcc4/oLV8/+tGPKm/rbWWXXXaZHHXUUX66OunzFlts4a9oNn78eHn55Zf9uNp5tNNOO1X20yd6G9g555wjJ554opx55pl++htuuKG88MILMmHCBD/u6aefLptssknVfrxAIK0AHUBppYiHAAIIIIAAAggggAACCCBQKoHFFltMtGPmkEMOkfvvv1+C27O0kjvuuKNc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ffbZ5mGeI4AAAggggAACCCCAAAIIIIBAhAQYAIpQZ2Va1XfeeUd23XVX6devX/C7S5cuMnXqVPn000+dWR933HEycaJ9olvnQexAAAEEEEAAAQQQQACB0hFIJkXq8/RTOmq0BIGiEzCXnym6KlKhbAgsW7ZM9thjD1m/fr306tVL+vfvL++++648+uij8vzzz8t9993HQE82oMkjVgLl3be0treuaoU1bguy4pdNpThithV7slEzW76u1XLKpGM2iiSPHAiE6cccFE+WvoDrdVNoHFe9bOeMLVbo+mer/FJuW7aMyAcBBBDItwBXAOVbvEDlXXjhhcHgj/7WW8DefvttWb58uZx66qmyZs0aOeyww+SZZ54pUO0oFgEEEEAAAQQQQAABBBBAAAEEcinAAFAudYso7+eee05Gjx4tV111lZSXlwc169Onj9x+++1y3XXXyebNm+XII4+UuXPnFlGtqQoCCCCAAAIIIIAAAggggAACCGRDgAGgbCgWeR7r1q0LrvoZN26cJBIJo7bnnHNOMAi0YcMGmTx5sixZssRIQwABBBBAAAEEEEAAAQQQQAABBKIrwABQdPsu7ZpXVlZKRUWFrF271nnM2WefLToQpLeHTZo0Saqqqpxp2YEAAggggAACCCCAAAIIIIAAAtESYAAoWv3VptrqLV/bbbddMMePDvC4tmuvvVaOPvpomT9/vkyZMiWYM8iVljgCCCCAAAIIIIAAAggggAACCERHgFXAotNXGdV0+vTpMm3aNNl///2DeYDGjh0brATWONOysjK5++67g4Gfp556SsaMGcMgUGMgHiPQTOCVtfc0i7ifhlkVxp2LuceVr5mSSDELsFpOMfdO+nVz9WOmr1NbvpnmmX6rcpeyFNqQOx1yRgABBBBAIPsCXAGUfdOizPG0006TI444QhYuXBj8PuOMM6z11FvFHnroIRk/frwsWLBAvvjiC2s6gggggAACCCCAAAIIIBATgWRSpL4uPz/ixQSVZiKQfwEGgPJvXpAS9TawRx99VP74xz/KoYceKjvssIOzHh07dpSZM2fKLbfcIj169HCmYwcCCCCAAAIIIIAAAggggAACCERDgFvAotFPWavliSeeKPrT2qa3g51++uly7LHHyptvvtlacvYjgAACCCCAAAIIIIAAAggggEARC3AFUBF3TjFUrUuXLrL33nsXQ1WoAwIIIIAAAggggAACCCCAAAIItFGAK4DaCBeHw3TZ+Dlz5gRNnTBhQhyaTBsRyJmAbRLXbBSWq3yzUTfyQCDfAnt0/r5R5CsbHjBirkA+JyXO9LWb6fEug3zGXW3IZz/kor2uduWiLPJEAAEEEEAgjAADQGG0YpZ23rx5MnHixKDVnsdkbDHrfpqLAAIIIIAAAggggAACCCBQQgIMAJVQZ2a7KToPkE4IzYYAAggggAACCCCAAAIIIIAAAtEWYAAo2v2X09rvtddesnHjxpyWQeYIIIAAAggggAACCCCAAAIIIJB7AQaAcm9MCQgggAACCCCAAAIIIIBAdAXq6sVL1uen/sw8kR9nSomlAKuAxbLbaTQCCCCAAAIIIIAAAggggAACCMRJgCuA4tTbjdq6cOFCefvtt0VX+qqurg7m+unevbv07dtXxowZI926dWuUmocIIIAAAggUv0CyZr1RybHtjzRin/5suBHTQKc/bW/EO11facQ0UHdBtRHv9G/LjZgGklJjjRO0C+RzFS3bimNhyrcdb28VUQQQQAABBAovwABQ4fsgrzV45pln5LTTTpOPP/7YWa5O/rzrrrvKxRdfLIcffrgzXeMdGzZskBdffFFqa2sbh43HmzdvDmKtpTMOJIAAAggggAACCCCAAAIIIIAAAm0W4BawNtNF78BrrrlGJk2aJCtXrpSddtpJ9t577+CKH23JyJEj5eyzzw4GfAYOHChz5syRI444Qk466SRJJpOtNlbT1NXVBWn1sesnlRHLyqck+I0AAggggAACCCCAAAIIIIBA7gW4Aij3xkVRwm233Sbnn3++TJkyRW699Vbp379/UC8diLnzzjtl2rRpsv3228v1118vGps1a5acd955ctddd8mIESPkoosuarEdXbp0CQaXWhssuvrqq4N82rdv32J+7EQAAQQQQAABBBBAAAEEEEAAgewJcAVQ9iyLOicd2Nlmm23kgQceaBj80QonEgk55ZRTgsGeM844Qz7//PMgNn78+GAQSI/RK4dSt2611EjNq7y8vMWflo5nHwIIIIAAAggggAACCCCAAAII5EaAAaDcuBZVrps2bRKd9FkHdTp16mSt28EHHxzctvXcc8817O/Vq5ccddRRsmbNGlm8eHFDnAcIIIAAAggggAACCCCAAAIIIBAtAW4Bi1Z/tam2qStz9Ooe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)

## 9 Session Info

Code

``` r
sessioninfo::session_info(pkgs = "attached")
```

    ─ Session info ───────────────────────────────────────────────────────────────
     setting  value
     version  R version 4.6.0 (2026-04-24)
     os       macOS 27.3
     system   aarch64, darwin23
     ui       X11
     language (EN)
     collate  en_NZ.UTF-8
     ctype    en_NZ.UTF-8
     tz       America/Mexico_City
     date     2026-12-01
     pandoc   3.14 @ /opt/homebrew/bin/ (via rmarkdown)
     quarto   1.8.27 @ /usr/local/bin/quarto

    ─ Packages ───────────────────────────────────────────────────────────────────
     package        * version date (UTC) lib source
     bonsai         * 0.4.1   2026-05-21 [1] CRAN (R 4.6.0)
     broom          * 1.0.13  2026-05-14 [1] CRAN (R 4.6.0)
     dengueriskcdmx * 0.1.0   2026-12-02 [1] local
     dials          * 1.4.4   2026-06-22 [1] CRAN (R 4.6.1)
     discrim        * 1.1.0   2025-12-02 [1] CRAN (R 4.6.0)
     doParallel     * 1.0.17  2022-02-07 [1] CRAN (R 4.6.0)
     dplyr          * 1.2.1   2026-04-03 [1] CRAN (R 4.6.0)
     forcats        * 1.0.1   2025-09-25 [1] CRAN (R 4.6.0)
     foreach        * 1.5.2   2022-02-02 [1] CRAN (R 4.6.0)
     ggplot2        * 4.0.3   2026-04-22 [1] CRAN (R 4.6.0)
     infer          * 1.1.0   2025-12-18 [1] CRAN (R 4.6.0)
     iterators      * 1.0.14  2022-02-05 [1] CRAN (R 4.6.0)
     kknn           * 1.4.1   2025-05-19 [1] CRAN (R 4.6.0)
     lubridate      * 1.9.5   2026-02-04 [1] CRAN (R 4.6.0)
     magrittr       * 2.0.5   2026-04-04 [1] CRAN (R 4.6.0)
     modeldata      * 1.6.0   2026-08-21 [1] CRAN (R 4.6.1)
     parsnip        * 1.6.0   2026-05-14 [1] CRAN (R 4.6.0)
     purrr          * 1.2.2   2026-04-10 [1] CRAN (R 4.6.0)
     readr          * 2.2.0   2026-02-19 [1] CRAN (R 4.6.0)
     recipes        * 1.4.0   2026-08-24 [1] CRAN (R 4.6.1)
     rsample        * 1.3.2   2026-01-30 [1] CRAN (R 4.6.0)
     scales         * 1.4.0   2025-04-24 [1] CRAN (R 4.6.0)
     sf             * 1.1-3   2026-09-11 [1] CRAN (R 4.6.1)
     skimr          * 2.2.2   2026-01-10 [1] CRAN (R 4.6.0)
     stringr        * 1.6.0   2025-11-04 [1] CRAN (R 4.6.0)
     tailor         * 0.1.0   2025-08-25 [1] CRAN (R 4.6.0)
     themis         * 1.1.0   2026-08-02 [1] CRAN (R 4.6.1)
     tibble         * 3.3.1   2026-01-11 [1] CRAN (R 4.6.0)
     tidymodels     * 1.5.0   2026-04-23 [1] CRAN (R 4.6.0)
     tidyr          * 1.3.2   2025-12-19 [1] CRAN (R 4.6.0)
     tidyverse      * 2.0.0   2023-02-22 [1] CRAN (R 4.6.0)
     tune           * 2.1.0   2026-04-17 [1] CRAN (R 4.6.0)
     workflows      * 1.3.0   2025-08-27 [1] CRAN (R 4.6.0)
     workflowsets   * 1.1.1   2025-05-27 [1] CRAN (R 4.6.0)
     yardstick      * 1.4.0   2026-04-07 [1] CRAN (R 4.6.0)

     [1] /Library/Frameworks/R.framework/Versions/4.6/Resources/library
     * ── Packages attached to the search path.

    ──────────────────────────────────────────────────────────────────────────────
