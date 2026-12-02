# Ecological Niche Model of *Aedes aegypti* in the Metropolitan Area of Mexico City using Machine Learning (2017-2024)

## 1 Objective

Predict the probability of the presence of *Aedes aegypti* in the Mexico
City Metropolitan Area using Machine Learning

## 2 Load the pkg

Code

\
`## R`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`tidyverse`](https://tidyverse.tidyverse.org)`)`` `\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`` `\
[`library`](https://rdrr.io/r/base/library.html)`(`[`tidymodels`](https://tidymodels.tidymodels.org)`)`` `\
[`library`](https://rdrr.io/r/base/library.html)`(`[`skimr`](https://docs.ropensci.org/skimr/)`)`` `\
[`library`](https://rdrr.io/r/base/library.html)`(`[`bonsai`](https://bonsai.tidymodels.org/)`)`` `\
`## Balanceo`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`themis`](https://github.com/tidymodels/themis)`)`` `\
[`library`](https://rdrr.io/r/base/library.html)`(``parallel``)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`doParallel`](https://github.com/RevolutionAnalytics/doparallel)`)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`discrim`](https://github.com/tidymodels/discrim)`)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`kknn`](https://github.com/KlausVigo/kknn)`)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`dengueriskcdmx`](https://github.com/fdzul/dengueriskcdmx)`)``   ``# data, study area and metrics_class()`\
`## External validation data (2025), provided by the package`\
`data_2025`` ``<-`` ``dengueriskcdmx``::`[`ae_aegypti_2025`](https://fdzul.github.io/dengueriskcdmx/reference/ae_aegypti_2025.md)

## 3 Load the dengue dataset and the area of interes

Code

\
`# Step 1.1 load the dataset ####`\
`# The package data already exclude the circular predictors (temperature,`\
`` # minimum temperature and elevation). The `split` column is dropped because the ``\
`# 80/20 partition is reproduced below with the same seed.`\
`data`` ``<-`` ``dengueriskcdmx``::`[`ae_aegypti_2017_2024`](https://fdzul.github.io/dengueriskcdmx/reference/ae_aegypti_2017_2024.md)` ``|>`\
`  ``dplyr``::`[`select`](https://dplyr.tidyverse.org/reference/select.html)`(``-``split``)`\
`# Step 1.2 load the area of interes ####`\
`aoi`` ``<-`` ``dengueriskcdmx``::`[`aoi`](https://fdzul.github.io/dengueriskcdmx/reference/aoi.md)

### 3.1 map of the study area and the dataset

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`mapgl`](https://walker-data.com/mapgl/)`)`\
[`maplibre`](https://walker-data.com/mapgl/reference/maplibre.html)`(``style ``=`` `[`carto_style`](https://walker-data.com/mapgl/reference/carto_style.html)`(``"positron"``)``,`\
`         zoom ``=`` ``10``,        ``# Initial zoom level`\
`  minZoom ``=`` ``5``,      ``# Prevent zooming out too far`\
`  maxZoom ``=`` ``18``,`\
`         bounds ``=`` ``data``)`` ``|>`\
`    `[`add_circle_layer`](https://walker-data.com/mapgl/reference/add_circle_layer.html)`(``id ``=`` ``"dengue"``,`\
`                     source ``=`` ``data``,`\
`                     circle_color ``=`` `[`match_expr`](https://walker-data.com/mapgl/reference/match_expr.html)`(`\
`                         column ``=`` ``"class"``,`\
`                         values ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"presence"``, ``"pseudoabs"``)``, ``# reemplaza por tus valores`\
`                         stops ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"#E01A59"``, ``"#0F9D58"``)``)``,`\
`                     circle_stroke_color ``=`` ``"white"``, ``# color = "white"`\
`                     circle_stroke_width ``=`` ``1``, ``# lwd = 0.5`\
`                     circle_radius ``=`` ``5``)`` ``|>`\
`    ``#    Capa 2 — polígono aoi (sin leyenda)`\
`    `[`add_fill_layer`](https://walker-data.com/mapgl/reference/add_fill_layer.html)`(``id ``=`` ``"aoi"``,`\
`                   source ``=`` ``aoi``,`\
`                   fill_color ``=`` ``"#ECB32D"``,`\
`                   fill_opacity ``=`` ``0.3``, ``# ajusta al gusto`\
`                   fill_outline_color ``=`` ``"black"``)`` ``|>`\
`    `[`add_line_layer`](https://walker-data.com/mapgl/reference/add_line_layer.html)`(``id           ``=`` ``"aoi-borde"``,`\
`                   source       ``=`` ``aoi``,      ``# misma fuente`\
`                   line_color   ``=`` ``"black"``,  ``# color = "black"`\
`                   line_width   ``=`` ``2``,        ``# lwd = 2`\
`                   line_opacity ``=`` ``1``)`` ``|>`\
`    `[`add_categorical_legend`](https://walker-data.com/mapgl/reference/map_legends.html)`(``legend_title ``=`` ``"Dengue"``,`\
`                           position ``=`` ``"bottom-left"``,`\
`                           values ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"presence"``, ``"pseudoabs"``)``, `\
`                           colors ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"#E01A59"``, ``"#0F9D58"``)``)`` ``|>`\
`    `[`add_fullscreen_control`](https://walker-data.com/mapgl/reference/add_fullscreen_control.html)`(``position ``=`` ``"top-left"``)`` ``|>`` `\
`    `[`add_navigation_control`](https://walker-data.com/mapgl/reference/add_navigation_control.html)`(``)`

## 4 Exploratory Data Analysis

### 4.1 glimpse of your data

Code

\
`data`` ``|>`\
`    ``dplyr``::`[`glimpse`](https://pillar.r-lib.org/reference/glimpse.html)`(``)`

### 4.2 Univariate EDA

Code

\
`# EDA Univariado ####`\
`skimr``::`[`skim`](https://docs.ropensci.org/skimr/reference/skim.html)`(``data`` ``|>`` ``sf``::`[`st_drop_geometry`](https://r-spatial.github.io/sf/reference/st_geometry.html)`(``)``)`

Code

\
`gtExtras``::`[`gt_plt_summary`](https://jthomasmock.github.io/gtExtras/reference/gt_plt_summary.html)`(``data`` ``|>`` ``sf``::`[`st_drop_geometry`](https://r-spatial.github.io/sf/reference/st_geometry.html)`(``)``)`

### 4.3 Multivariate EDA

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`corrplot`](https://github.com/taiyun/corrplot)`)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`ggplot2`](https://ggplot2.tidyverse.org)`)`\
`#library(dplyr)`\
`data`` ``|>`\
`    ``sf``::`[`st_drop_geometry`](https://r-spatial.github.io/sf/reference/st_geometry.html)`(``)`` ``|>`\
`  ``dplyr``::`[`select_if`](https://dplyr.tidyverse.org/reference/select_all.html)`(``is.numeric``)`` ``|>`\
`  `[`cor`](https://rdrr.io/r/stats/cor.html)`(``)`` ``|>`\
`  `[`corrplot`](https://rdrr.io/pkg/corrplot/man/corrplot.html)`(``method``=`` ``"number"``, `\
`           type``=``"upper"``,`\
`           order``=``"hclust"``, `\
`           tl.col``=``"black"``)`

Clustered correlation map of the predictors
([`pheatmap::pheatmap()`](https://rdrr.io/pkg/pheatmap/man/pheatmap.html)):

Code

\
`data`` ``|>`\
`  ``sf``::`[`st_drop_geometry`](https://r-spatial.github.io/sf/reference/st_geometry.html)`(``)`` ``|>`\
`  ``dplyr``::`[`select`](https://dplyr.tidyverse.org/reference/select.html)`(``dplyr``::`[`where`](https://tidyselect.r-lib.org/reference/where.html)`(``is.numeric``)``)`` ``|>`\
`  ``stats``::`[`cor`](https://rdrr.io/r/stats/cor.html)`(``)`` ``|>`\
`  ``pheatmap``::`[`pheatmap`](https://rdrr.io/pkg/pheatmap/man/pheatmap.html)`(``color ``=`` `[`rev`](https://rspatial.github.io/terra/reference/flip.html)`(``grDevices``::`[`hcl.colors`](https://rdrr.io/r/grDevices/palettes.html)`(``100``, ``"Spectral"``)``)``,`\
`                     breaks ``=`` `[`seq`](https://rdrr.io/r/base/seq.html)`(``-``1``, ``1``, length.out ``=`` ``101``)``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`see`](https://easystats.github.io/see/)`)`` ``# for plotting`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`ggraph`](https://ggraph.data-imaginist.com)`)`` ``# needs to be loaded`\
\
`dat`` ``<-`` ``data`` ``|>`` `\
`    ``sf``::`[`st_drop_geometry`](https://r-spatial.github.io/sf/reference/st_geometry.html)`(``)`` ``|>`\
`    ``dplyr``::`[`select_if`](https://dplyr.tidyverse.org/reference/select_all.html)`(``is.numeric``)`` `\
[`plot`](https://rdrr.io/r/graphics/plot.default.html)`(``correlation``::`[`correlation`](https://easystats.github.io/correlation/reference/correlation.html)`(``dat``,`\
`                              partial ``=`` ``TRUE``)``)`` ``+`\
`    ``ggraph``::`[`scale_edge_color_continuous`](https://ggraph.data-imaginist.com/reference/scale_edge_colour.html)`(``low ``=`` ``"#E01A59"``, `\
`                                        high ``=`` ``"#0F9D58"``)`

### 4.4 Response Variable

#### 4.4.1 Table

Code

\
`# Balanceo`\
`data`` ``|>`\
`    ``sf``::`[`st_drop_geometry`](https://r-spatial.github.io/sf/reference/st_geometry.html)`(``)`` ``|>`\
`    ``dplyr``::`[`group_by`](https://dplyr.tidyverse.org/reference/group_by.html)`(``class``)`` ``|>`` `\
`    ``dplyr``::`[`count`](https://dplyr.tidyverse.org/reference/count.html)`(``name ``=`` ``'frec'``)`` ``|>`\
`    ``dplyr``::`[`ungroup`](https://dplyr.tidyverse.org/reference/group_by.html)`(``)`` ``|>`\
`    ``dplyr``::`[`mutate`](https://dplyr.tidyverse.org/reference/mutate.html)`(`` Porc``=`` ``frec``/`[`sum`](https://rdrr.io/r/base/sum.html)`(``frec``)``)`` ``|>`\
`    ``gt``::`[`gt`](https://gt.rstudio.com/reference/gt.html)`(``)`

#### 4.4.2 Graph

Code

\
`data`` ``|>`\
`    ``sf``::`[`st_drop_geometry`](https://r-spatial.github.io/sf/reference/st_geometry.html)`(``)`` ``|>`\
`    ``dplyr``::`[`group_by`](https://dplyr.tidyverse.org/reference/group_by.html)`(``class``)`` ``|>`` `\
`    ``dplyr``::`[`count`](https://dplyr.tidyverse.org/reference/count.html)`(``name ``=`` ``'frec'``)`` ``|>`\
`    ``dplyr``::`[`ungroup`](https://dplyr.tidyverse.org/reference/group_by.html)`(``)`` ``|>`\
`    ``dplyr``::`[`mutate`](https://dplyr.tidyverse.org/reference/mutate.html)`(``Porc``=`` ``frec``/`[`sum`](https://rdrr.io/r/base/sum.html)`(``frec``)``)`` ``|>`\
`    ``ggplot2``::`[`ggplot`](https://ggplot2.tidyverse.org/reference/ggplot.html)`(``ggplot2``::`[`aes`](https://ggplot2.tidyverse.org/reference/aes.html)`(``x``=`` ``class``, `\
`                                 y``=`` ``Porc``)``)`` ``+`\
`    ``ggplot2``::`[`geom_segment`](https://ggplot2.tidyverse.org/reference/geom_segment.html)`(``ggplot2``::`[`aes`](https://ggplot2.tidyverse.org/reference/aes.html)`(``xend ``=`` ``class``, `\
`                                       y ``=`` ``0``, `\
`                                       yend``=``Porc``)``, `\
`                          color``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"#0F9D58"``,``"#E01A59"``)``, `\
`                          linewidth``=`` ``1``)`` ``+`\
`    ``ggplot2``::`[`geom_point`](https://ggplot2.tidyverse.org/reference/geom_point.html)`(``size``=``5``, `\
`                        color``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"#0F9D58"``,``"#E01A59"``)``)`` ``+`\
`    ``ggplot2``::`[`coord_flip`](https://ggplot2.tidyverse.org/reference/coord_flip.html)`(``)`` ``+`\
`    ``ggplot2``::`[`scale_y_continuous`](https://ggplot2.tidyverse.org/reference/scale_continuous.html)`(``labels ``=`` ``scales``::`[`percent_format`](https://scales.r-lib.org/reference/percent_format.html)`(``)``)`` ``+`\
`    ``ggplot2``::`[`labs`](https://ggplot2.tidyverse.org/reference/labs.html)`(``title``=`` ``'Porcentaje de Registros de Ae. aegypti'``, `\
`                  y ``=`` ``"Porcentaje"``, `\
`                  x ``=`` ``""``)`` ``+`\
`    ``ggplot2``::`[`theme_bw`](https://ggplot2.tidyverse.org/reference/ggtheme.html)`(``)`

## 5 Modeling

### 5.1 Train-Test Split

Initial split

Code

\
`# . Train-Test Split ####`\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`` ``# Semilla para aleatorios`\
`split`` ``<-`` ``data`` ``|>`\
`    ``rsample``::`[`initial_split`](https://rsample.tidymodels.org/reference/initial_split.html)`(``prop ``=`` ``0.8``, `\
`                           strata ``=`` ``class``)`

Train

Code

\
`train`` ``<-`` ``rsample``::`[`training`](https://rsample.tidymodels.org/reference/initial_split.html)`(``split``)`\
[`dim`](https://rdrr.io/r/base/dim.html)`(``train``)`

Test

Code

\
`test`` ``<-`` ``rsample``::`[`testing`](https://rsample.tidymodels.org/reference/initial_split.html)`(``split``)`\
[`dim`](https://rdrr.io/r/base/dim.html)`(``test``)`

### 5.2 Preprocessing

#### 5.2.1 Without Balance

Code

\
`receta`` ``<-`` ``train`` ``|>`\
`    ``sf``::`[`st_drop_geometry`](https://r-spatial.github.io/sf/reference/st_geometry.html)`(``)`` ``|>`\
`    ``#dplyr::select(class, dplyr::starts_with("bio")) |>`\
`    ``recipes``::`[`recipe`](https://recipes.tidymodels.org/reference/recipe.html)`(``class`` ``~`` ``.`` ``)`` ``|>``## Crea la receta `\
`    ``## Eliminar variables que no usaremos`\
`    ``# step_rm() |>`\
`    ``## Crear nuevas variables (insight desde el EDA)`\
`    ``#recipes::step_mutate(temperature = temperature/1000) |>`\
`    ``## Imputar los datos `\
`    ``# step_impute_mean()`\
`    ``recipes``::`[`step_impute_knn`](https://recipes.tidymodels.org/reference/step_impute_knn.html)`(``recipes``::`[`all_predictors`](https://recipes.tidymodels.org/reference/has_role.html)`(``)`` ``)`` ``|>`\
`    ``## Estandarizacion/Normalizacion de numericas`\
`    ``recipes``::`[`step_normalize`](https://recipes.tidymodels.org/reference/step_normalize.html)`(``recipes``::`[`all_numeric`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``,`\
`                            ``-``recipes``::`[`all_outcomes`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``)`` ``|>`\
`    ``## Crear una categoría "otros" que agrupe a categorias pequeñas`\
`    ``recipes``::`[`step_other`](https://recipes.tidymodels.org/reference/step_other.html)`(``recipes``::`[`all_nominal`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``, `\
`                        ``-``recipes``::`[`all_outcomes`](https://recipes.tidymodels.org/reference/has_role.html)`(``)`` , `\
`                        threshold ``=`` ``0.07``, `\
`                        other ``=`` ``"otros"``)`` ``|>`\
`    ``## Crear una categoría "new" para observaciones con labels "no muestreados"`\
`    ``recipes``::`[`step_novel`](https://recipes.tidymodels.org/reference/step_novel.html)`(``recipes``::`[`all_nominal`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``, `\
`                        ``-``recipes``::`[`all_outcomes`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``, `\
`                        new_level ``=`` ``"new"``)`` ``|>`\
`    ``## Crear variables indicadoras para cada categoría`\
`    ``recipes``::`[`step_dummy`](https://recipes.tidymodels.org/reference/step_dummy.html)`(``recipes``::`[`all_nominal`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``, `\
`                        ``-``recipes``::`[`all_outcomes`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``)`` ``|>`\
`  ``#recipes::step_pca(recipes::all_numeric(), threshold = 0.8) |>`\
`    ``## Eliminar automáticamente variables con alta correlacion `\
`    ``## para evitar la multicolinealidad xi ~ xj`\
`    ``recipes``::`[`step_corr`](https://recipes.tidymodels.org/reference/step_corr.html)`(``recipes``::`[`all_numeric`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``,`\
`                       ``-``recipes``::`[`all_outcomes`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``, `\
`                       threshold ``=`` ``0.80``)`` ``|>`\
`    ``recipes``::`[`step_nzv`](https://recipes.tidymodels.org/reference/step_nzv.html)`(`[`all_predictors`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``)`

Code

\
`receta`` `\
`receta``  ``|>`\
`    ``recipes``::`[`prep`](https://recipes.tidymodels.org/reference/prep.html)`(``)`` ``|>`\
`    ``recipes``::`[`bake`](https://recipes.tidymodels.org/reference/bake.html)`(``new_data ``=`` ``NULL``)`` ``|>`\
`    ``dplyr``::`[`glimpse`](https://pillar.r-lib.org/reference/glimpse.html)`(``)`

#### 5.2.2 Balance using Upsampling

Code

\
`receta_upsamping`` ``<-`` ``train`` ``|>`\
`    ``sf``::`[`st_drop_geometry`](https://r-spatial.github.io/sf/reference/st_geometry.html)`(``)`` ``|>`\
`    ``#dplyr::select(class, dplyr::starts_with("bio")) |>`\
`    ``recipes``::`[`recipe`](https://recipes.tidymodels.org/reference/recipe.html)`(``class`` ``~`` ``.`` ``)`` ``|>``## Crea la receta `\
`    ``## Eliminar variables que no usaremos`\
`    ``# step_rm() |>`\
`    ``## Crear nuevas variables (insight desde el EDA)`\
`    ``#recipes::step_mutate(temperature = temperature/1000) |>`\
`    ``## Imputar los datos `\
`    ``# step_impute_mean()`\
`    ``recipes``::`[`step_impute_knn`](https://recipes.tidymodels.org/reference/step_impute_knn.html)`(``recipes``::`[`all_predictors`](https://recipes.tidymodels.org/reference/has_role.html)`(``)`` ``)`` ``|>`\
`    ``## Estandarizacion/Normalizacion de numericas`\
`    ``recipes``::`[`step_normalize`](https://recipes.tidymodels.org/reference/step_normalize.html)`(``recipes``::`[`all_numeric`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``,`\
`                            ``-``recipes``::`[`all_outcomes`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``)`` ``|>`\
`    ``## Crear una categoría "otros" que agrupe a categorias pequeñas`\
`    ``recipes``::`[`step_other`](https://recipes.tidymodels.org/reference/step_other.html)`(``recipes``::`[`all_nominal`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``, `\
`                        ``-``recipes``::`[`all_outcomes`](https://recipes.tidymodels.org/reference/has_role.html)`(``)`` , `\
`                        threshold ``=`` ``0.07``, `\
`                        other ``=`` ``"otros"``)`` ``|>`\
`    ``## Crear una categoría "new" para observaciones con labels "no muestreados"`\
`    ``recipes``::`[`step_novel`](https://recipes.tidymodels.org/reference/step_novel.html)`(``recipes``::`[`all_nominal`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``, `\
`                        ``-``recipes``::`[`all_outcomes`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``, `\
`                        new_level ``=`` ``"new"``)`` ``|>`\
`    ``## Crear variables indicadoras para cada categoría`\
`    ``recipes``::`[`step_dummy`](https://recipes.tidymodels.org/reference/step_dummy.html)`(``recipes``::`[`all_nominal`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``, `\
`                        ``-``recipes``::`[`all_outcomes`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``)`` ``|>`\
`  ``#recipes::step_pca(recipes::all_numeric(), threshold = 0.8) |>`\
`    ``## Eliminar automáticamente variables con alta correlacion `\
`    ``## para evitar la multicolinealidad xi ~ xj`\
`    ``recipes``::`[`step_corr`](https://recipes.tidymodels.org/reference/step_corr.html)`(``recipes``::`[`all_numeric`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``,`\
`                       ``-``recipes``::`[`all_outcomes`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``, `\
`                       threshold ``=`` ``0.80``)`` ``|>`\
`    ``recipes``::`[`step_nzv`](https://recipes.tidymodels.org/reference/step_nzv.html)`(`[`all_predictors`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``)`` ``|>`` ``# near zero variance`\
`    ``## Balancear usando upsampling`\
`    ``## over_ratio implica que vamos a llevar a la clase minoritaria a `\
`    ``## alrededor de 90% de filas que la mayoritaria`\
`    ``themis``::`[`step_upsample`](https://themis.tidymodels.org/reference/step_upsample.html)`(``class``, `\
`                          over_ratio``=`` ``0.90``, `\
`                          skip``=`` ``TRUE``, `\
`                          seed ``=`` ``345``)`

Code

\
`receta_upsamping`` `\
\
`receta_upsamping``  ``|>`\
`    ``recipes``::`[`prep`](https://recipes.tidymodels.org/reference/prep.html)`(``)`` ``|>`\
`    ``recipes``::`[`bake`](https://recipes.tidymodels.org/reference/bake.html)`(``new_data ``=`` ``NULL``)`` ``|>`\
`    ``dplyr``::`[`glimpse`](https://pillar.r-lib.org/reference/glimpse.html)`(``)`

#### 5.2.3 Balance with importance_weights

Code

\
`# peso de las presencias = razon de clases del conjunto de entrenamiento`\
`n_pres`` ``<-`` `[`sum`](https://rdrr.io/r/base/sum.html)`(``train``$``class`` ``==`` ``"presence"``)`\
`n_abs``  ``<-`` `[`sum`](https://rdrr.io/r/base/sum.html)`(``train``$``class`` ``==`` ``"pseudoabs"``)`\
`w_pres`` ``<-`` ``n_abs`` ``/`` ``n_pres`\
`w_pres`\
\
`train_iw`` ``<-`` ``train`` ``|>`` `\
`    ``dplyr``::`[`mutate`](https://dplyr.tidyverse.org/reference/mutate.html)`(``## crear la variable con los pesos`\
`        case_wts ``=`` `[`ifelse`](https://rdrr.io/r/base/ifelse.html)`(``class`` ``==`` ``"presence"``, ``w_pres``, ``1``)``,`\
`        ``## crea el vector de importancia ponderada`\
`        case_wts ``=`` ``recipes``::`[`importance_weights`](https://hardhat.tidymodels.org/reference/importance_weights.html)`(``case_wts``)``)`

Code

\
`receta_iw`` ``<-`` ``train_iw`` ``|>`\
`  ``sf``::`[`st_drop_geometry`](https://r-spatial.github.io/sf/reference/st_geometry.html)`(``)`` ``|>`\
`  ``recipes``::`[`recipe`](https://recipes.tidymodels.org/reference/recipe.html)`(``class`` ``~`` ``.`` ``)`` ``|>``## Crea la receta`\
`  ``#recipes::step_indicate_na(urban, tree, ia) |>`\
`    ``## Eliminar variables que no usaremos`\
`    ``# step_rm() |>`\
`  `\
`    ``## Crear nuevas variables (insight desde el EDA)`\
`    ``#recipes::step_mutate(temperature = temperature/1000) |>`\
`    ``## Imputar los datos `\
`    ``# step_impute_mean()`\
`  ``recipes``::`[`step_impute_knn`](https://recipes.tidymodels.org/reference/step_impute_knn.html)`(``recipes``::`[`all_predictors`](https://recipes.tidymodels.org/reference/has_role.html)`(``)`` ``)`` ``|>`\
`    ``## Estandarizacion/Normalizacion de numericas`\
`  ``recipes``::`[`step_normalize`](https://recipes.tidymodels.org/reference/step_normalize.html)`(``recipes``::`[`all_numeric`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``, `\
`                             ``-``recipes``::`[`all_outcomes`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``)`` ``|>`\
`    ``## Crear una categoría "otros" que agrupe a categorias pequeñas`\
`  ``recipes``::`[`step_other`](https://recipes.tidymodels.org/reference/step_other.html)`(``recipes``::`[`all_nominal`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``, `\
`                        ``-``recipes``::`[`all_outcomes`](https://recipes.tidymodels.org/reference/has_role.html)`(``)`` , `\
`                        threshold ``=`` ``0.07``, `\
`                        other ``=`` ``"otros"``)`` ``|>`\
`    ``## Crear una categoría "new" para observaciones con labels "no muestreados"`\
`  ``recipes``::`[`step_novel`](https://recipes.tidymodels.org/reference/step_novel.html)`(``recipes``::`[`all_nominal`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``, `\
`                        ``-``recipes``::`[`all_outcomes`](https://recipes.tidymodels.org/reference/has_role.html)`(``)`` , `\
`                        new_level ``=`` ``"new"``)`` ``|>`\
`  ``## Crear variables indicadoras para cada categoría`\
`    ``recipes``::`[`step_dummy`](https://recipes.tidymodels.org/reference/step_dummy.html)`(``recipes``::`[`all_nominal`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``, `\
`                        ``-``recipes``::`[`all_outcomes`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``)`` ``|>`\
`  ``#recipes::step_pca(recipes::all_numeric(), threshold = 0.8) |>`\
`    ``## Crear variables indicadoras para cada categoría`\
`    ``# recipes::step_dummy(all_nominal(), -all_outcomes() ) |># Dummy`\
`    ``## Eliminar automáticamente variables con alta correlacion `\
`    ``## para evitar la multicolinealidad xi ~ xj`\
`  ``recipes``::`[`step_corr`](https://recipes.tidymodels.org/reference/step_corr.html)`(``recipes``::`[`all_numeric`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``,`\
`                       ``-``recipes``::`[`all_outcomes`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``, `\
`                       threshold ``=`` ``0.8``)`` ``|>`\
`  ``recipes``::`[`step_nzv`](https://recipes.tidymodels.org/reference/step_nzv.html)`(`[`all_predictors`](https://recipes.tidymodels.org/reference/has_role.html)`(``)``)`\
`    ``## Tambien podemos eliminar variables con multicolinealidad "a mano"`\
`    ``#recipes::step_rm(suhi_night, suhi_day,wordcover)`

Code

\
`receta_iw`\
\
`receta_iw`` ``|>`\
`    ``recipes``::`[`prep`](https://recipes.tidymodels.org/reference/prep.html)`(``)`` ``|>`\
`    ``recipes``::`[`bake`](https://recipes.tidymodels.org/reference/bake.html)`(``new_data ``=`` ``NULL``)`` ``|>`\
`    ``dplyr``::`[`glimpse`](https://pillar.r-lib.org/reference/glimpse.html)`(``)`

### 5.3 Hyperparameter Optimization and Training

#### 5.3.1 Resamping (Cross Validation)

##### 5.3.1.1 upsampling

Code

\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``123456789``)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`tidysdm`](https://github.com/EvolEcolGroup/tidysdm)`)`\
`sp_block_cv``  ``<-`` ``TRUE`\
`if``(``sp_block_cv`` ``==`` ``TRUE``)``{`\
`  ``# Resampling with spatial block cross validation`\
`cv`` ``<-`` ``spatialsample``::`[`spatial_block_cv`](https://spatialsample.tidymodels.org/reference/spatial_block_cv.html)`(``train``,`\
`                                      method ``=`` ``"random"``,`\
`                                      repeats ``=`` ``4``,`\
`                                      v ``=`` ``5``)`\
[`autoplot`](https://ggplot2.tidyverse.org/reference/autoplot.html)`(``cv``)`` ``+`\
`    ``ggplot2``::`[`geom_sf`](https://ggplot2.tidyverse.org/reference/ggsf.html)`(``data ``=`` ``aoi``,`\
`                     fill ``=`` ``NA``,`\
`                     col ``=`` ``"black"``,`\
`                     lwd ``=`` ``0.5``)`\
`}`` ``else``{`\
`  ``# # Resampling with stratify cross validation`\
`cv`` ``<-`` ``rsample``::`[`vfold_cv`](https://rsample.tidymodels.org/reference/vfold_cv.html)`(``train`` ``|>`` ``sf``::`[`st_drop_geometry`](https://r-spatial.github.io/sf/reference/st_geometry.html)`(``)``, `\
`                        v ``=`` ``5``, `\
`                        repeats ``=`` ``4``, `\
`                        strata ``=`` ``class``)`\
`}`

##### 5.3.1.2 Importancie Weigths

Code

\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``123456789``)`\
\
[`library`](https://rdrr.io/r/base/library.html)`(`[`tidysdm`](https://github.com/EvolEcolGroup/tidysdm)`)`\
`sp_block_cv``  ``<-`` ``TRUE`\
`if``(``sp_block_cv`` ``==`` ``TRUE``)``{`\
`  ``# Resampling with spatial block cross validation`\
`cv_iw`` ``<-`` ``spatialsample``::`[`spatial_block_cv`](https://spatialsample.tidymodels.org/reference/spatial_block_cv.html)`(``train_iw``,`\
`                                      method ``=`` ``"random"``,`\
`                                      repeats ``=`` ``4``,`\
`                                      v ``=`` ``5``)`\
[`autoplot`](https://ggplot2.tidyverse.org/reference/autoplot.html)`(``cv_iw``)`` ``+`\
`    ``ggplot2``::`[`geom_sf`](https://ggplot2.tidyverse.org/reference/ggsf.html)`(``data ``=`` ``aoi``,`\
`                     fill ``=`` ``NA``,`\
`                     col ``=`` ``"black"``,`\
`                     lwd ``=`` ``0.5``)`\
`}`` ``else``{`\
`  ``# # Resampling with stratify cross validation`\
`cv_iw`` ``<-`` ``rsample``::`[`vfold_cv`](https://rsample.tidymodels.org/reference/vfold_cv.html)`(``train_iw`` ``|>`` ``sf``::`[`st_drop_geometry`](https://r-spatial.github.io/sf/reference/st_geometry.html)`(``)``, `\
`                        v ``=`` ``5``, `\
`                        repeats ``=`` ``4``, `\
`                        strata ``=`` ``class``)`\
`}`

#### 5.3.2 Metrics

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`yardstick`](https://github.com/tidymodels/yardstick)`)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`tidysdm`](https://github.com/EvolEcolGroup/tidysdm)`)`\
`metricas`` ``<-`` ``yardstick``::`[`metric_set`](https://yardstick.tidymodels.org/reference/metric_set.html)`(``yardstick``::`[`sens`](https://yardstick.tidymodels.org/reference/sens.html)`, ``# 1a metrica: la que optimiza tune_bayes`\
`                                  ``roc_auc``,`\
`                                  ``yardstick``::`[`spec`](https://yardstick.tidymodels.org/reference/spec.html)`,`\
`                                  ``bal_accuracy``,`\
`                                  ``pr_auc``, `\
`                                  ``accuracy``, `\
`                                  ``boyce_cont``, `\
`                                  ``tss_max``, `\
`                                  ``kap``)`\
`metricas`

#### 5.3.3 Activate Parallelization

Code

\
`parallel``::`[`detectCores`](https://rdrr.io/r/parallel/detectCores.html)`(``logical``=``FALSE``)`\
\
`cl`` ``<-`` ``parallel``::`[`makePSOCKcluster`](https://rdrr.io/r/parallel/makeCluster.html)`(`[`as.integer`](https://rdrr.io/r/base/integer.html)`(`[`Sys.getenv`](https://rdrr.io/r/base/Sys.getenv.html)`(``"N_CORES"``, ``"25"``)``)``)`\
`doParallel``::`[`registerDoParallel`](https://rdrr.io/pkg/doParallel/man/registerDoParallel.html)`(``cl``)`

### 5.4 Model specification

#### 5.4.1 Mexnet

Code

\
`maxnet_ms`` ``<-`` ``tidysdm``::`[`maxent`](https://evolecolgroup.github.io/tidysdm/reference/maxent.html)`(``feature_classes ``=`` ``tune``::`[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``,`\
`                              regularization_multiplier ``=`` ``tune``::`[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``)`

#### 5.4.2 Logistic Regresion

Code

\
`lr_ms`` ``<-`` ``parsnip``::`[`logistic_reg`](https://parsnip.tidymodels.org/reference/logistic_reg.html)`(``)`` ``|>`` `\
`  ``parsnip``::`[`set_engine`](https://parsnip.tidymodels.org/reference/set_engine.html)`(``"glm"``)`` ``|>`` `\
`  ``parsnip``::`[`set_mode`](https://parsnip.tidymodels.org/reference/set_args.html)`(``"classification"``)`

#### 5.4.3 Logistic Regresion With ElasticNet

Code

\
`lre_ms`` ``<-`` ``parsnip``::`[`logistic_reg`](https://parsnip.tidymodels.org/reference/logistic_reg.html)`(``penalty ``=`` `[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``, `\
`                                 mixture ``=`` `[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)`` ``)`` ``|>`` `\
`  ``parsnip``::`[`set_engine`](https://parsnip.tidymodels.org/reference/set_engine.html)`(``"glmnet"``, `\
`             family ``=`` ``"binomial"``)`` ``|>`` `\
`  ``parsnip``::`[`set_mode`](https://parsnip.tidymodels.org/reference/set_args.html)`(``"classification"``)`

#### 5.4.4 Generalized Additive Model

Code

\
`gam_ms`` ``<-`` ``parsnip``::`[`gen_additive_mod`](https://parsnip.tidymodels.org/reference/gen_additive_mod.html)`(``select_features ``=`` ``FALSE``,`\
`                                     adjust_deg_free ``=`` ``tune``::`[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``)`` ``|>`\
`  ``parsnip``::`[`set_engine`](https://parsnip.tidymodels.org/reference/set_engine.html)`(``"mgcv"``)`` ``|>`\
`  ``parsnip``::`[`set_mode`](https://parsnip.tidymodels.org/reference/set_args.html)`(``"classification"``)`

#### 5.4.5 MARS

Code

\
`mars_ms`` ``<-`` ``parsnip``::`[`mars`](https://parsnip.tidymodels.org/reference/mars.html)`(``num_terms ``=`` `[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``, `\
`                         prod_degree ``=`` `[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``, `\
`                         prune_method``=`` `[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``)`` ``|>`\
`  ``parsnip``::`[`set_engine`](https://parsnip.tidymodels.org/reference/set_engine.html)`(``"earth"``)`` ``|>`\
`  ``parsnip``::`[`set_mode`](https://parsnip.tidymodels.org/reference/set_args.html)`(``"classification"``)`

#### 5.4.6 Naive Bayes

Code

\
`nbay_ms`` ``<-`` ``parsnip``::`[`naive_Bayes`](https://parsnip.tidymodels.org/reference/naive_Bayes.html)`(``smoothness ``=`` ``tune``::`[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``)``  ``|>`\
`  ``parsnip``::`[`set_engine`](https://parsnip.tidymodels.org/reference/set_engine.html)`(``"naivebayes"``)`` ``|>`\
`  ``parsnip``::`[`set_mode`](https://parsnip.tidymodels.org/reference/set_args.html)`(``"classification"``)`

#### 5.4.7 K Nearest Neighbor

Code

\
`knn_ms`` ``<-`` ``parsnip``::`[`nearest_neighbor`](https://parsnip.tidymodels.org/reference/nearest_neighbor.html)`(``neighbors ``=`` `[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``,`\
`                                    weight_func ``=`` `[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``,`\
`                                    dist_power ``=`` `[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``)`` ``|>`\
`  ``parsnip``::`[`set_engine`](https://parsnip.tidymodels.org/reference/set_engine.html)`(``"kknn"``)`` ``|>`\
`  ``parsnip``::`[`set_mode`](https://parsnip.tidymodels.org/reference/set_args.html)`(``"classification"``)`

#### 5.4.8 Decision Tree

Code

\
`dt_ms`` ``<-`` ``parsnip``::`[`decision_tree`](https://parsnip.tidymodels.org/reference/decision_tree.html)`(``cost_complexity ``=`` ``parsnip``::`[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``,`\
`                                tree_depth ``=`` ``parsnip``::`[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``,`\
`                                min_n ``=`` ``parsnip``::`[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``)`` ``|>`\
`  ``parsnip``::`[`set_engine`](https://parsnip.tidymodels.org/reference/set_engine.html)`(``"rpart"``)`` ``|>`\
`  ``parsnip``::`[`set_mode`](https://parsnip.tidymodels.org/reference/set_args.html)`(``"classification"``)`\
\
`dt_ms`

#### 5.4.9 Random Forest

https://www.tidymodels.org/find/parsnip/
https://parsnip.tidymodels.org//reference/details_rand_forest_ranger.html

Code

\
`rf_ms`` ``<-`` ``parsnip``::`[`rand_forest`](https://parsnip.tidymodels.org/reference/rand_forest.html)`(``mtry ``=`` `[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``, `\
`                              trees ``=`` `[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``, `\
`                              min_n ``=`` `[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)`` ``)`` ``|>`\
`    ``parsnip``::`[`set_engine`](https://parsnip.tidymodels.org/reference/set_engine.html)`(``"ranger"``, `\
`                        ``# opciones específicas del engine `\
`                        importance ``=`` ``"impurity"``)`` ``|>`\
`    ``parsnip``::`[`set_mode`](https://parsnip.tidymodels.org/reference/set_args.html)`(``"classification"``)`\
\
`rf_ms`

#### 5.4.10 LightGBM

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`bonsai`](https://bonsai.tidymodels.org/)`)`\
`lgbm_ms`` ``<-`` ``parsnip``::`[`boost_tree`](https://parsnip.tidymodels.org/reference/boost_tree.html)`(``mtry ``=`` ``tune``::`[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``, `\
`                               trees ``=`` ``tune``::`[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``, `\
`                               tree_depth ``=`` ``tune``::`[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``,`\
`                               loss_reduction ``=`` ``tune``::`[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``, `\
`                               learn_rate``=`` ``tune``::`[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``)`` ``|>`\
`    ``parsnip``::`[`set_engine`](https://parsnip.tidymodels.org/reference/set_engine.html)`(``"lightgbm"``)`` ``|>`\
`    ``parsnip``::`[`set_mode`](https://parsnip.tidymodels.org/reference/set_args.html)`(``"classification"``)`

#### 5.4.11 XGBoost

Code

\
`xgb_ms`` ``<-`` ``parsnip``::`[`boost_tree`](https://parsnip.tidymodels.org/reference/boost_tree.html)`(``mtry ``=`` ``tune``::`[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``, `\
`                              trees ``=`` ``tune``::`[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``, `\
`                              tree_depth ``=`` ``tune``::`[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``,`\
`                              loss_reduction ``=`` ``tune``::`[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``, `\
`                              learn_rate``=`` ``tune``::`[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``)`` ``|>`\
`    ``parsnip``::`[`set_engine`](https://parsnip.tidymodels.org/reference/set_engine.html)`(``"xgboost"``,`\
`                        nthread``=`` ``2``)`` ``|>`\
`    ``parsnip``::`[`set_mode`](https://parsnip.tidymodels.org/reference/set_args.html)`(``"classification"``)`

#### 5.4.12 Multilayer Perceptron (Neural Network)

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`nnet`](http://www.stats.ox.ac.uk/pub/MASS4/)`)`\
`mlp_ms`` ``<-`` ``parsnip``::`[`mlp`](https://parsnip.tidymodels.org/reference/mlp.html)`(``hidden_units ``=`` ``tune``::`[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``,`\
`                       penalty ``=`` ``tune``::`[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``,`\
`                       epochs ``=`` ``tune``::`[`tune`](https://hardhat.tidymodels.org/reference/tune.html)`(``)``)`` ``|>`\
`    ``parsnip``::`[`set_engine`](https://parsnip.tidymodels.org/reference/set_engine.html)`(``"nnet"``)`` ``|>`\
`    ``parsnip``::`[`set_mode`](https://parsnip.tidymodels.org/reference/set_args.html)`(``"classification"``)`

### 5.5 Workflow

#### 5.5.1 Without data balancing

##### 5.5.1.1 MaxNet

Code

\
`maxnet_wflow``    ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`` `\
`  ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta``)`` ``|>`` `\
`  ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``maxnet_ms``)`

##### 5.5.1.2 Logistic Regression

Code

\
`lr_wflow``    ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`` `\
`  ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta``)`` ``|>`` `\
`  ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``lr_ms``)`

##### 5.5.1.3 Logistic Regresion With ElasticNet

Code

\
`rle_wflow`` ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`\
`    ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta``)`` ``|>`\
`    ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``lre_ms``)`\
`rle_wflow`

##### 5.5.1.4 Generalized Additive Model

Code

\
`pred_vars``   ``<-`` ``recipes``::`[`prep`](https://recipes.tidymodels.org/reference/prep.html)`(``receta``)`` ``|>`` `\
`  ``recipes``::`[`bake`](https://recipes.tidymodels.org/reference/bake.html)`(``new_data ``=`` ``NULL``)`` ``|>`\
`  ``dplyr``::`[`select`](https://dplyr.tidyverse.org/reference/select.html)`(``-``class``)`` ``|>`` `\
`  `[`names`](https://rspatial.github.io/terra/reference/names.html)`(``)`\
`gam_formula`` ``<-`` `[`reformulate`](https://rdrr.io/r/stats/delete.response.html)`(`[`paste0`](https://rdrr.io/r/base/paste.html)`(``"s("``, ``pred_vars``, ``", k = 3)"``)``, `\
`                           response ``=`` ``"class"``)`\
`gam_wflow`` ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`` `\
`  ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta``)`` ``|>`` `\
`  ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``gam_ms``, formula ``=`` ``gam_formula``)`

##### 5.5.1.5 MARS

Code

\
`mars_wflow`` ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`\
`    ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta``)`` ``|>`\
`    ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``mars_ms``)`\
`mars_wflow`

##### 5.5.1.6 Naive Bayes

Code

\
`nbay_wflow`` ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`\
`    ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta``)`` ``|>`\
`    ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``nbay_ms``)`\
`nbay_wflow`

##### 5.5.1.7 K Nearest Neighbor

Code

\
`knn_wflow`` ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`\
`    ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta`` ``|>`` `\
`                              `[`step_sample`](https://recipes.tidymodels.org/reference/step_sample.html)`(``size ``=`` ``5000``)``)`` ``|>`\
`    ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``knn_ms``)`\
`knn_wflow`

##### 5.5.1.8 Decision Tree

Code

\
`dt_wflow`` ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`\
`  ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta``)`` ``|>`\
`  ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``dt_ms``)`` `\
`dt_wflow`

##### 5.5.1.9 Random Forest

Code

\
`rf_wflow`` ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`\
`  ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta``)`` ``|>`\
`  ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``rf_ms``)`` `\
`rf_wflow`` `

##### 5.5.1.10 LightGBM

Code

\
`lgbm_wflow`` ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`\
`    ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta``)`` ``|>`\
`    ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``lgbm_ms``)`` `\
`lgbm_wflow`

##### 5.5.1.11 XGBoost

Code

\
`xgb_wflow`` ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`` `\
`    ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta``)`` ``|>`` `\
`    ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``xgb_ms``)`` `\
\
`xgb_wflow`

##### 5.5.1.12 Multilayer Perceptron (Neural Network)

Code

\
`mlp_wflow`` ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`\
`    ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta``)`` ``|>`\
`    ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``mlp_ms``)`\
`mlp_wflow`

#### 5.5.2 With data balancing

##### 5.5.2.1 MaxNet

Code

\
`maxnet_wflow_up``    ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`` `\
`  ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta_upsamping``)`` ``|>`` `\
`  ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``maxnet_ms``)`

##### 5.5.2.2 Logistic Regresion

Code

\
`lr_wflow_up``    ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`` `\
`  ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta_upsamping``)`` ``|>`` `\
`  ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``lr_ms``)`

##### 5.5.2.3 Logistic Regresion With ElasticNet

Code

\
`rle_wflow_up`` ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`\
`    ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta_upsamping``)`` ``|>`\
`    ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``lre_ms``)`\
`rle_wflow_up`

##### 5.5.2.4 Generalized Additive Model

Code

\
`pred_vars``   ``<-`` ``recipes``::`[`prep`](https://recipes.tidymodels.org/reference/prep.html)`(``receta``)`` ``|>`` `\
`  ``recipes``::`[`bake`](https://recipes.tidymodels.org/reference/bake.html)`(``new_data ``=`` ``NULL``)`` ``|>`\
`  ``dplyr``::`[`select`](https://dplyr.tidyverse.org/reference/select.html)`(``-``class``)`` ``|>`` `\
`  `[`names`](https://rspatial.github.io/terra/reference/names.html)`(``)`\
`gam_formula`` ``<-`` `[`reformulate`](https://rdrr.io/r/stats/delete.response.html)`(`[`paste0`](https://rdrr.io/r/base/paste.html)`(``"s("``, ``pred_vars``, ``", k = 3)"``)``, `\
`                           response ``=`` ``"class"``)`\
`gam_wflow_up`` ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`\
`  ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta_upsamping``)`` ``|>`` `\
`  ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``gam_ms``, formula ``=`` ``gam_formula``)`

##### 5.5.2.5 MARS

Code

\
`mars_wflow_up`` ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`\
`    ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta_upsamping``)`` ``|>`\
`    ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``mars_ms``)`\
`mars_wflow_up`

##### 5.5.2.6 Naive Bayes

Code

\
`nbay_wflow_up`` ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`\
`    ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta_upsamping``)`` ``|>`\
`    ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``nbay_ms``)`\
`nbay_wflow_up`

##### 5.5.2.7 K Nearest Neighbor

Code

\
`knn_wflow_up`` ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`\
`    ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta_upsamping`` ``|>`` `\
`                              `[`step_sample`](https://recipes.tidymodels.org/reference/step_sample.html)`(``size ``=`` ``5000``)``)`` ``|>`\
`    ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``knn_ms``)`\
`knn_wflow_up`

##### 5.5.2.8 Decision Tree

Code

\
`dt_wflow_iw`` ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`\
`  ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta_iw``)`` ``|>`\
`  ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``dt_ms``)`` ``|>`\
`  ``workflows``::`[`add_case_weights`](https://workflows.tidymodels.org/reference/add_case_weights.html)`(``case_wts``)`\
`dt_wflow_iw`

##### 5.5.2.9 Random Forest

Code

\
`rf_wflow_iw`` ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`\
`  ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta_iw``)`` ``|>`\
`  ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``rf_ms``)`` ``|>`\
`  ``workflows``::`[`add_case_weights`](https://workflows.tidymodels.org/reference/add_case_weights.html)`(``case_wts``)`\
`rf_wflow_iw`` `

##### 5.5.2.10 LightGBM

Code

\
`lgbm_wflow_up`` ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`\
`    ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta_upsamping``)`` ``|>`\
`    ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``lgbm_ms``)`` `\
`lgbm_wflow_up`

##### 5.5.2.11 XGBoost

Code

\
`xgb_wflow_iw`` ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`` `\
`    ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta_iw``)`` ``|>`` `\
`    ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``xgb_ms``)`` ``|>`` `\
`    ``workflows``::`[`add_case_weights`](https://workflows.tidymodels.org/reference/add_case_weights.html)`(``case_wts``)`` ``## Aquí agregamos los pesos`\
\
`xgb_wflow_iw`` `

##### 5.5.2.12 Multilayer Perceptron (Neural Network)

Code

\
`mlp_wflow_up`` ``<-`` ``workflows``::`[`workflow`](https://workflows.tidymodels.org/reference/workflow.html)`(``)`` ``|>`\
`    ``workflows``::`[`add_recipe`](https://workflows.tidymodels.org/reference/add_recipe.html)`(``receta_upsamping``)`` ``|>`\
`    ``workflows``::`[`add_model`](https://workflows.tidymodels.org/reference/add_model.html)`(``mlp_ms``)`\
`mlp_wflow_up`

### 5.6 Hyperparameter tuning

#### 5.6.1 Search Grid

##### 5.6.1.1 MaxNet

Code

\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345789``)`\
`maxnet_grid`` ``<-`` ``maxnet_ms`` ``|>`\
`  ``workflowsets``::`[`extract_parameter_set_dials`](https://hardhat.tidymodels.org/reference/hardhat-extract.html)`(``)`` ``|>`\
`  ``recipes``::`[`update`](https://rdrr.io/r/stats/update.html)`(``feature_classes ``=`` ``tidysdm``::`[`feature_classes`](https://evolecolgroup.github.io/tidysdm/reference/maxent_params.html)`(``values ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"l"``,`\
`                                                                        ``"lq"``,`\
`                                                                        ``"lqp"``,`\
`                                                                        ``"lqph"``,`\
`                                                                        ``"lqpht"``)``)``,`\
`                  regularization_multiplier ``=`` ``tidysdm``::`[`regularization_multiplier`](https://evolecolgroup.github.io/tidysdm/reference/maxent_params.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``0.5``,``4``)``)``)`` ``|>`\
`  ``dials``::`[`grid_space_filling`](https://dials.tidymodels.org/reference/grid_space_filling.html)`(``size ``=`` ``100``)`

##### 5.6.1.2 Logistic Regresion

##### 5.6.1.3 Logistic Regresion with Elasticnet (LRE)

Code

\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345789``)`\
`lre_grid`` ``<-`` `[`crossing`](https://tidyr.tidyverse.org/reference/expand.html)`(``penalty ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``0.1``, ``0.01``, ``0.001``)``,`\
`                     mixture ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``0.1``, ``0.3``, ``0.6``, ``0.9``)``)`\
\
`lre_grid`` `

##### 5.6.1.4 Generalized Additive Model

Code

\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345789``)`\
`gam_grid`` ``<-`` ``gam_ms`` ``|>`\
`  ``workflowsets``::`[`extract_parameter_set_dials`](https://hardhat.tidymodels.org/reference/hardhat-extract.html)`(``)`` ``|>`\
`  ``dials``::`[`grid_space_filling`](https://dials.tidymodels.org/reference/grid_space_filling.html)`(``size ``=`` ``100``)`

##### 5.6.1.5 Multivariate Adaptative Regresion Splines (MARS)

Code

\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345789``)`\
`mars_grid`` ``<-`` ``tidyr``::`[`crossing`](https://tidyr.tidyverse.org/reference/expand.html)`(``num_terms``=`` ``3``:``7``, `\
`                             prod_degree``=`` ``1``:``2``, `\
`                             prune_method``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``'backward'``, ``'forward'``)``)`\
\
\
`mars_grid`` `

##### 5.6.1.6 Naive Bayes

Code

\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345789``)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`discrim`](https://github.com/tidymodels/discrim)`)`\
`nbay_grid`` ``<-`` ``tibble``::`[`tibble`](https://tibble.tidyverse.org/reference/tibble.html)`(``smoothness``=`` `[`seq`](https://rdrr.io/r/base/seq.html)`(``from ``=`` ``0.5``, to ``=`` ``2``, by ``=`` ``0.1``)``)`\
\
`nbay_grid`` `

##### 5.6.1.7 K Nearest Neighbor

Code

\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345789``)`\
`knn_grid`` ``<-`` ``knn_ms`` ``|>`\
`    ``workflowsets``::`[`extract_parameter_set_dials`](https://hardhat.tidymodels.org/reference/hardhat-extract.html)`(``)`` ``|>`\
`    ``recipes``::`[`update`](https://rdrr.io/r/stats/update.html)`(``weight_func ``=`` ``dials``::`[`weight_func`](https://dials.tidymodels.org/reference/weight_func.html)`(`[`c`](https://rdrr.io/r/base/c.html)`(``"biweight"``,`\
`                                                       ``"rectangular"``)``)``)`` ``|>`\
`    ``dials``::`[`grid_space_filling`](https://dials.tidymodels.org/reference/grid_space_filling.html)`(``size ``=`` ``100``)`\
\
`knn_grid`` `

##### 5.6.1.8 Decision Tree

Code

\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345789``)`\
`dt_grid`` ``<-`` ``dt_ms`` ``|>`\
`  ``workflowsets``::`[`extract_parameter_set_dials`](https://hardhat.tidymodels.org/reference/hardhat-extract.html)`(``)`` ``|>`\
`  ``recipes``::`[`update`](https://rdrr.io/r/stats/update.html)`(`\
`                  ``#tree_depth = dials::tree_depth(range= c(1, 8)),`\
`                  ``# `\
`                  ``#tree_depth= dials::tree_depth(range= c(3, 8)),`\
`                  ``# porcentajes de un dígito (1% o 2% a 5%)`\
`                  min_n ``=`` ``dials``::`[`min_n`](https://dials.tidymodels.org/reference/trees.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``3``, ``15``)``)`\
`                  ``)`` ``|>`\
`  ``dials``::`[`grid_space_filling`](https://dials.tidymodels.org/reference/grid_space_filling.html)`(``size ``=`` ``100``)`\
`dt_grid`

##### 5.6.1.9 Random Forest

Code

\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345789``)`\
`rf_grid`` ``<-`` ``rf_ms`` ``|>`\
`  ``workflowsets``::`[`extract_parameter_set_dials`](https://hardhat.tidymodels.org/reference/hardhat-extract.html)`(``)`` ``|>`\
`  ``recipes``::`[`update`](https://rdrr.io/r/stats/update.html)`(``# porcentajes de las filas (0.5% min y 5% max)`\
`                  min_n ``=`` ``dials``::`[`min_n`](https://dials.tidymodels.org/reference/trees.html)`(``range ``=``  `[`c`](https://rdrr.io/r/base/c.html)`(``3``, ``15``)``)``,`\
`                  ``## 18 columnas sqrt(10, 11) = 3 aprox 4, min = 3-1 = 2, max = 3 +3`\
`                  mtry ``=`` ``dials``::`[`mtry`](https://dials.tidymodels.org/reference/mtry.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``2``, ``6``)``)``,`\
`                  ``##`\
`                  trees ``=`` ``dials``::`[`trees`](https://dials.tidymodels.org/reference/trees.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``100``, ``1000``)``)``)`` ``|>`\
`  ``dials``::`[`grid_space_filling`](https://dials.tidymodels.org/reference/grid_space_filling.html)`(``size ``=`` ``100``)`\
`rf_grid`

##### 5.6.1.10 LightGBM

Code

\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345789``)`\
`lgbm_grid`` ``<-`` ``lgbm_ms`` ``|>`\
`    ``## preguntamos los parametros tuneables del modelo`\
`    ``workflowsets``::`[`extract_parameter_set_dials`](https://hardhat.tidymodels.org/reference/hardhat-extract.html)`(``)`` ``|>`\
`    ``## Vamos a definir un rango para el min_n y mtry`\
`    ``recipes``::`[`update`](https://rdrr.io/r/stats/update.html)`(`\
`        ``## 17 columnas sqrt(10, 11) = 4 aprox 4, min = 3-1 = 2, max = 3 +3`\
`        mtry ``=`` ``dials``::`[`mtry`](https://dials.tidymodels.org/reference/mtry.html)`(``range``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``2``, ``6``)``)``,`\
`        ``## Cantidad de árboles en el proceso de boosting`\
`        ``### Cantidad de arboles (suele ser cantidades grandes)`\
`        trees``=`` ``dials``::`[`trees`](https://dials.tidymodels.org/reference/trees.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``100``, ``1000``)``)``,`\
`        ``## Profundidad de cada arbol`\
`        tree_depth``=`` ``dials``::`[`tree_depth`](https://dials.tidymodels.org/reference/trees.html)`(``range``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``3``, ``6``)``)`\
`        ``## Los otros hiperparam los dejamos por default`\
`    ``)`` ``|>`\
`    ``## En Boosting se suelen tener mallas grandes, porque estos modelos`\
`    ``## son muy sensibles a los hiperparametros y ademas tienen una `\
`    ``## gran cantidad de hiperparametros`\
`    ``#grid_latin_hypercube(size = 40)`\
`    ``dials``::`[`grid_space_filling`](https://dials.tidymodels.org/reference/grid_space_filling.html)`(``size ``=`` ``100``)`\
\
`lgbm_grid`` `

##### 5.6.1.11 XGBoost

Code

\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
`xgb_grid`` ``<-`` ``xgb_ms`` ``|>`\
`    ``## preguntamos los parametros tuneables del modelo`\
`    ``workflowsets``::`[`extract_parameter_set_dials`](https://hardhat.tidymodels.org/reference/hardhat-extract.html)`(``)`` ``|>`\
`    ``## Vamos a definir un rango para el min_n y mtry`\
`    ``recipes``::`[`update`](https://rdrr.io/r/stats/update.html)`(`\
`        ``## 18 columnas sqrt(10, 11) = 3 aprox 4, min = 3-1, max = 3 +3`\
`        mtry ``=`` ``dials``::`[`mtry`](https://dials.tidymodels.org/reference/mtry.html)`(``range``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``2``, ``6``)``)``,`\
`        ``## Cantidad de árboles en el proceso de boosting`\
`        trees``=`` ``dials``::`[`trees`](https://dials.tidymodels.org/reference/trees.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``100``, ``1000``)``)``,`\
`        ``## Profundidad de cada arbol`\
`        tree_depth``=`` ``dials``::`[`tree_depth`](https://dials.tidymodels.org/reference/trees.html)`(``range``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``3``, ``6``)``)`\
`        ``## Los otros hiperparam los dejamos por default`\
`    ``)`` ``|>`` `\
`    ``## En Boosting se suelen tener mallas grandes, porque estos modelos`\
`    ``## son muy sensibles a los hiperparametros y ademas tienen una `\
`    ``## gran cantidad de hiperparametros`\
`    ``#grid_latin_hypercube(size = 40)`\
`    ``dials``::`[`grid_space_filling`](https://dials.tidymodels.org/reference/grid_space_filling.html)`(``size ``=`` ``100``)`\
\
`xgb_grid`` `

##### 5.6.1.12 Multilayer Perceptron (Neural Network)

Code

\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345789``)`\
`mlp_grid`` ``<-`` ``mlp_ms`` ``|>`\
`    ``workflowsets``::`[`extract_parameter_set_dials`](https://hardhat.tidymodels.org/reference/hardhat-extract.html)`(``)`` ``|>`\
`    ``## dataset pequeño (100 filas train): mantenemos la red chica`\
`    ``recipes``::`[`update`](https://rdrr.io/r/stats/update.html)`(`\
`        hidden_units ``=`` ``dials``::`[`hidden_units`](https://dials.tidymodels.org/reference/dropout.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``1``, ``8``)``)``,`\
`        penalty ``=`` ``dials``::`[`penalty`](https://dials.tidymodels.org/reference/penalty.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``-``4``, ``0``)``)``,`\
`        epochs ``=`` ``dials``::`[`epochs`](https://dials.tidymodels.org/reference/dropout.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``50``, ``300``)``)`\
`    ``)`` ``|>`\
`    ``dials``::`[`grid_space_filling`](https://dials.tidymodels.org/reference/grid_space_filling.html)`(``size ``=`` ``100``)`\
\
`mlp_grid`` `

#### 5.6.2 Search Mesh Training with Cross Validation

##### 5.6.2.1 Without data balancing

###### 5.6.2.1.1 Maxnet

Code

\
`maxnet_pset`` ``<-`` ``maxnet_ms`` ``|>`\
`    ``workflowsets``::`[`extract_parameter_set_dials`](https://hardhat.tidymodels.org/reference/hardhat-extract.html)`(``)`` ``|>`\
`    ``recipes``::`[`update`](https://rdrr.io/r/stats/update.html)`(`\
`        feature_classes ``=`` ``tidysdm``::`[`feature_classes`](https://evolecolgroup.github.io/tidysdm/reference/maxent_params.html)`(``values ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"l"``,``"lq"``,`\
`                                                              ``"lqp"``,`\
`                                                              ``"lqph"``,``"lqpht"``)``)``,`\
`        regularization_multiplier ``=`` ``tidysdm``::`[`regularization_multiplier`](https://evolecolgroup.github.io/tidysdm/reference/maxent_params.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``0.5``, ``4``)``)`\
`    ``)`\
\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)``; `[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
`maxnet_tuned`` ``<-`` ``tune``::`[`tune_bayes`](https://tune.tidymodels.org/reference/tune_bayes.html)`(``maxnet_wflow``, `\
`                                 resamples ``=`` ``cv``, `\
`                                 param_info ``=`` ``maxnet_pset``,`\
`                                 initial ``=`` ``15``,`\
`                                 iter ``=`` ``25``,`\
`                                 metrics ``=`` ``metricas``, `\
`                                 control ``=`` ``tune``::`[`control_bayes`](https://tune.tidymodels.org/reference/control_bayes.html)`(``allow_par ``=`` ``T``, `\
`                                                               save_pred ``=`` ``T``,`\
`                                                               no_improve ``=`` ``10``, `\
`                                                               verbose ``=`` ``FALSE``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

###### 5.6.2.1.2 Logistic Regresion

Code

\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)``; `[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
`#lr_res <- tune::tune_grid(lr_wflow, `\
`#                              resamples = cv, `\
`#                              metrics = metricas,`\
`#                              control = tune::control_resamples(`\
`#                                                                 save_pred = T))`\
`lr_tuned`` ``<-`` ``tune``::`[`fit_resamples`](https://tune.tidymodels.org/reference/fit_resamples.html)`(``lr_wflow``, `\
`                              resamples ``=`` ``cv``, `\
`                              metrics ``=`` ``metricas``,`\
`                              control ``=`` ``tune``::`[`control_resamples`](https://tune.tidymodels.org/reference/control_grid.html)`(``save_pred ``=`` ``T``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

###### 5.6.2.1.3 Logistic Regresion ElasticNet

Code

\
`## penalty en escala log10: 0.001-0.1 -> range log10 = c(-3, -1)`\
`lre_pset`` ``<-`` ``dials``::`[`parameters`](https://dials.tidymodels.org/reference/parameters.html)`(`\
`    ``dials``::`[`penalty`](https://dials.tidymodels.org/reference/penalty.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``-``3``, ``-``1``)``)``,`\
`    ``dials``::`[`mixture`](https://dials.tidymodels.org/reference/mixture.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``0.1``, ``0.9``)``)`\
`)`\
\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
`lre_tuned`` ``<-`` ``tune``::`[`tune_bayes`](https://tune.tidymodels.org/reference/tune_bayes.html)`(``rle_wflow``, ``## Modelo`\
`                              resamples ``=`` ``cv``, ``## Crossvalidation`\
`                              param_info ``=`` ``lre_pset``, ``## Espacio de búsqueda`\
`                              initial ``=`` ``15``,`\
`                              iter ``=`` ``25``,`\
`                              metrics ``=`` ``metricas``, ``## Metricas`\
`                              control ``=`` ``tune``::`[`control_bayes`](https://tune.tidymodels.org/reference/control_bayes.html)`(``allow_par ``=`` ``T``, save_pred ``=`` ``T``,`\
`                                                            no_improve ``=`` ``10``, verbose ``=`` ``FALSE``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

###### 5.6.2.1.4 Generalized Additive Model

Code

\
`gam_pset`` ``<-`` ``gam_ms`` ``|>`\
`    ``workflowsets``::`[`extract_parameter_set_dials`](https://hardhat.tidymodels.org/reference/hardhat-extract.html)`(``)`\
\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)``; `[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
`gam_tuned`` ``<-`` ``tune``::`[`tune_bayes`](https://tune.tidymodels.org/reference/tune_bayes.html)`(``gam_wflow``, `\
`                              resamples ``=`` ``cv``, `\
`                              param_info ``=`` ``gam_pset``,`\
`                              initial ``=`` ``15``,`\
`                              iter ``=`` ``25``,`\
`                              metrics ``=`` ``metricas``, `\
`                              control ``=`` ``tune``::`[`control_bayes`](https://tune.tidymodels.org/reference/control_bayes.html)`(``allow_par ``=`` ``T``, save_pred ``=`` ``T``,`\
`                                                            no_improve ``=`` ``10``, verbose ``=`` ``FALSE``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

###### 5.6.2.1.5 Multivariate Adaptative Regresion Splines (MARS)

Code

\
`mars_pset`` ``<-`` ``dials``::`[`parameters`](https://dials.tidymodels.org/reference/parameters.html)`(`\
`    ``dials``::`[`num_terms`](https://dials.tidymodels.org/reference/num_comp.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``3``, ``12``)``)``,`\
`    ``dials``::`[`prod_degree`](https://dials.tidymodels.org/reference/degree.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``1``, ``2``)``)``,`\
`    ``dials``::`[`prune_method`](https://dials.tidymodels.org/reference/prune_method.html)`(``values ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``'backward'``, ``'forward'``)``)`\
`)`\
\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
`mars_tuned`` ``<-`` ``tune``::`[`tune_bayes`](https://tune.tidymodels.org/reference/tune_bayes.html)`(``mars_wflow``, ``## Modelo`\
`                               resamples ``=`` ``cv``, ``## Crossvalidation`\
`                               param_info ``=`` ``mars_pset``, ``## Espacio de búsqueda`\
`                               initial ``=`` ``15``,`\
`                               iter ``=`` ``25``,`\
`                               metrics ``=`` ``metricas``, ``## Metricas`\
`                               control ``=`` ``tune``::`[`control_bayes`](https://tune.tidymodels.org/reference/control_bayes.html)`(``allow_par ``=`` ``T``, save_pred ``=`` ``T``,`\
`                                                             no_improve ``=`` ``10``, verbose ``=`` ``FALSE``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

###### 5.6.2.1.6 Naive Bayes

Code

\
`#nbay_pset <- dials::parameters(dials::Laplace(range = c(0.5, 3)))`\
`nbay_pset`` ``<-`` ``dials``::`[`parameters`](https://dials.tidymodels.org/reference/parameters.html)`(``dials``::`[`smoothness`](https://dials.tidymodels.org/reference/smoothness.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``0.5``, ``2``)``)``)`\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
`nbay_tuned`` ``<-`` ``tune``::`[`tune_bayes`](https://tune.tidymodels.org/reference/tune_bayes.html)`(``nbay_wflow``, ``## Modelo`\
`                               resamples ``=`` ``cv``, ``## Crossvalidation`\
`                               param_info ``=`` ``nbay_pset``, ``## Espacio de búsqueda`\
`                               initial ``=`` ``15``,`\
`                               iter ``=`` ``25``,`\
`                               metrics ``=`` ``metricas``, ``## Metricas`\
`                               control ``=`` ``tune``::`[`control_bayes`](https://tune.tidymodels.org/reference/control_bayes.html)`(``allow_par ``=`` ``T``, save_pred ``=`` ``T``,`\
`                                                             no_improve ``=`` ``10``, verbose ``=`` ``FALSE``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

###### 5.6.2.1.7 K Nearest Neighbor

Code

\
`knn_pset`` ``<-`` ``knn_ms`` ``|>`\
`    ``workflowsets``::`[`extract_parameter_set_dials`](https://hardhat.tidymodels.org/reference/hardhat-extract.html)`(``)`` ``|>`\
`    ``recipes``::`[`update`](https://rdrr.io/r/stats/update.html)`(``weight_func ``=`` ``dials``::`[`weight_func`](https://dials.tidymodels.org/reference/weight_func.html)`(`[`c`](https://rdrr.io/r/base/c.html)`(``"biweight"``, ``"rectangular"``)``)``)`\
\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`kknn`](https://github.com/KlausVigo/kknn)`)`\
`knn_tuned`` ``<-`` ``tune``::`[`tune_bayes`](https://tune.tidymodels.org/reference/tune_bayes.html)`(``knn_wflow``, ``## Modelo`\
`                              resamples ``=`` ``cv``, ``## Crossvalidation`\
`                              param_info ``=`` ``knn_pset``, ``## Espacio de búsqueda`\
`                              initial ``=`` ``15``,`\
`                              iter ``=`` ``25``,`\
`                              metrics ``=`` ``metricas``, ``## Metricas`\
`                              control ``=`` ``tune``::`[`control_bayes`](https://tune.tidymodels.org/reference/control_bayes.html)`(``allow_par ``=`` ``T``, save_pred ``=`` ``T``,`\
`                                                            no_improve ``=`` ``10``, verbose ``=`` ``FALSE``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

###### 5.6.2.1.8 Decision Tree

Code

\
`dt_pset`` ``<-`` ``dt_ms`` ``|>`\
`    ``workflowsets``::`[`extract_parameter_set_dials`](https://hardhat.tidymodels.org/reference/hardhat-extract.html)`(``)`` ``|>`\
`    ``recipes``::`[`update`](https://rdrr.io/r/stats/update.html)`(``min_n ``=`` ``dials``::`[`min_n`](https://dials.tidymodels.org/reference/trees.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``2``, ``15``)``)``)`\
\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
`dt_tuned`` ``<-`` ``tune``::`[`tune_bayes`](https://tune.tidymodels.org/reference/tune_bayes.html)`(``dt_wflow``, ``## Modelo`\
`                             resamples ``=`` ``cv``, ``## Crossvalidation`\
`                             param_info ``=`` ``dt_pset``, ``## Espacio de búsqueda`\
`                             initial ``=`` ``15``,`\
`                             iter ``=`` ``25``,`\
`                             metrics ``=`` ``metricas``, ``## Metricas`\
`                             control ``=`` ``tune``::`[`control_bayes`](https://tune.tidymodels.org/reference/control_bayes.html)`(``allow_par ``=`` ``T``, save_pred ``=`` ``T``,`\
`                                                           no_improve ``=`` ``10``, verbose ``=`` ``FALSE``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

###### 5.6.2.1.9 Random Forest

Code

\
`rf_pset`` ``<-`` ``rf_ms`` ``|>`\
`    ``workflowsets``::`[`extract_parameter_set_dials`](https://hardhat.tidymodels.org/reference/hardhat-extract.html)`(``)`` ``|>`\
`    ``recipes``::`[`update`](https://rdrr.io/r/stats/update.html)`(`\
`        min_n ``=`` ``dials``::`[`min_n`](https://dials.tidymodels.org/reference/trees.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``2``, ``6``)``)``,`\
`        mtry ``=`` ``dials``::`[`mtry`](https://dials.tidymodels.org/reference/mtry.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``2``, ``9``)``)``,`\
`        trees ``=`` ``dials``::`[`trees`](https://dials.tidymodels.org/reference/trees.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``100``, ``1000``)``)`\
`    ``)`\
\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
`rf_tuned`` ``<-`` ``tune``::`[`tune_bayes`](https://tune.tidymodels.org/reference/tune_bayes.html)`(``rf_wflow``, ``## Modelo`\
`                             resamples ``=`` ``cv``, ``## Crossvalidation`\
`                             param_info ``=`` ``rf_pset``, ``## Espacio de búsqueda`\
`                             initial ``=`` ``15``,`\
`                             iter ``=`` ``25``,`\
`                             metrics ``=`` ``metricas``, ``## Metricas`\
`                             control ``=`` ``tune``::`[`control_bayes`](https://tune.tidymodels.org/reference/control_bayes.html)`(``allow_par ``=`` ``T``, save_pred ``=`` ``T``,`\
`                                                           no_improve ``=`` ``10``, verbose ``=`` ``FALSE``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

###### 5.6.2.1.10 LightGBM

Code

\
`lgbm_pset`` ``<-`` ``lgbm_ms`` ``|>`\
`    ``workflowsets``::`[`extract_parameter_set_dials`](https://hardhat.tidymodels.org/reference/hardhat-extract.html)`(``)`` ``|>`\
`    ``recipes``::`[`update`](https://rdrr.io/r/stats/update.html)`(`\
`        mtry ``=`` ``dials``::`[`mtry`](https://dials.tidymodels.org/reference/mtry.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``2``, ``9``)``)``,`\
`        trees ``=`` ``dials``::`[`trees`](https://dials.tidymodels.org/reference/trees.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``100``, ``1000``)``)``,`\
`        tree_depth ``=`` ``dials``::`[`tree_depth`](https://dials.tidymodels.org/reference/trees.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``3``, ``10``)``)`\
`    ``)`\
\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
`lgbm_tuned`` ``<-`` ``tune``::`[`tune_bayes`](https://tune.tidymodels.org/reference/tune_bayes.html)`(``lgbm_wflow``, ``## Modelo`\
`                               resamples ``=`` ``cv``, ``## Crossvalidation`\
`                               param_info ``=`` ``lgbm_pset``, ``## Espacio de búsqueda`\
`                               initial ``=`` ``15``,`\
`                               iter ``=`` ``25``,`\
`                               metrics ``=`` ``metricas``, ``## Metricas`\
`                               control ``=`` ``tune``::`[`control_bayes`](https://tune.tidymodels.org/reference/control_bayes.html)`(``allow_par ``=`` ``T``, save_pred ``=`` ``T``,`\
`                                                             no_improve ``=`` ``10``, verbose ``=`` ``FALSE``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

###### 5.6.2.1.11 XGBoost

Code

\
`xgb_pset`` ``<-`` ``xgb_ms`` ``|>`\
`    ``workflowsets``::`[`extract_parameter_set_dials`](https://hardhat.tidymodels.org/reference/hardhat-extract.html)`(``)`` ``|>`\
`    ``recipes``::`[`update`](https://rdrr.io/r/stats/update.html)`(`\
`        mtry ``=`` ``dials``::`[`mtry`](https://dials.tidymodels.org/reference/mtry.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``2``, ``9``)``)``,`\
`        trees ``=`` ``dials``::`[`trees`](https://dials.tidymodels.org/reference/trees.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``100``, ``1000``)``)``,`\
`        tree_depth ``=`` ``dials``::`[`tree_depth`](https://dials.tidymodels.org/reference/trees.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``3``, ``10``)``)`\
`    ``)`\
\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
`xgb_tuned`` ``<-`` ``tune``::`[`tune_bayes`](https://tune.tidymodels.org/reference/tune_bayes.html)`(``xgb_wflow``, ``## Modelo`\
`                              resamples ``=`` ``cv``, ``## Crossvalidation`\
`                              param_info ``=`` ``xgb_pset``, ``## Espacio de búsqueda`\
`                              initial ``=`` ``15``,`\
`                              iter ``=`` ``25``,`\
`                              metrics ``=`` ``metricas``, ``## Metricas`\
`                              control ``=`` ``tune``::`[`control_bayes`](https://tune.tidymodels.org/reference/control_bayes.html)`(``allow_par ``=`` ``T``, save_pred ``=`` ``T``,`\
`                                                            no_improve ``=`` ``10``, verbose ``=`` ``FALSE``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

###### 5.6.2.1.12 Multilayer Perceptron (Neural Network)

Code

\
`## Espacio de búsqueda (mismo rango que mlp_grid, sin fijar la malla)`\
`mlp_pset`` ``<-`` ``mlp_ms`` ``|>`\
`    ``workflowsets``::`[`extract_parameter_set_dials`](https://hardhat.tidymodels.org/reference/hardhat-extract.html)`(``)`` ``|>`\
`    ``recipes``::`[`update`](https://rdrr.io/r/stats/update.html)`(`\
`        hidden_units ``=`` ``dials``::`[`hidden_units`](https://dials.tidymodels.org/reference/dropout.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``1``, ``8``)``)``,`\
`        penalty ``=`` ``dials``::`[`penalty`](https://dials.tidymodels.org/reference/penalty.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``-``4``, ``0``)``)``,`\
`        epochs ``=`` ``dials``::`[`epochs`](https://dials.tidymodels.org/reference/dropout.html)`(``range ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``50``, ``300``)``)`\
`    ``)`\
\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
`mlp_tuned`` ``<-`` ``tune``::`[`tune_bayes`](https://tune.tidymodels.org/reference/tune_bayes.html)`(``mlp_wflow``, ``## Modelo`\
`                              resamples ``=`` ``cv``, ``## Crossvalidation`\
`                              param_info ``=`` ``mlp_pset``, ``## Espacio de búsqueda`\
`                              initial ``=`` ``15``, ``## Puntos iniciales (space-filling)`\
`                              iter ``=`` ``25``, ``## Iteraciones de optimización bayesiana`\
`                              metrics ``=`` ``metricas``, ``## Metricas`\
`                              control ``=`` ``tune``::`[`control_bayes`](https://tune.tidymodels.org/reference/control_bayes.html)`(``allow_par ``=`` ``T``,`\
`                                                            save_pred ``=`` ``T``,`\
`                                                            no_improve ``=`` ``10``,`\
`                                                            verbose ``=`` ``FALSE``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

##### 5.6.2.2 With data balancing

###### 5.6.2.2.1 Maxnet

Code

\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)``; `[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
`maxnet_tuned_wdb`` ``<-`` ``tune``::`[`tune_bayes`](https://tune.tidymodels.org/reference/tune_bayes.html)`(``maxnet_wflow_up``, `\
`                                     resamples ``=`` ``cv``, `\
`                                     param_info ``=`` ``maxnet_pset``,`\
`                                     initial ``=`` ``15``,`\
`                                     iter ``=`` ``25``,`\
`                                     metrics ``=`` ``metricas``, `\
`                                     control ``=`` ``tune``::`[`control_bayes`](https://tune.tidymodels.org/reference/control_bayes.html)`(``allow_par ``=`` ``T``, save_pred ``=`` ``T``,`\
`                                                                   no_improve ``=`` ``10``, verbose ``=`` ``FALSE``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

###### 5.6.2.2.2 Logistic Regresion

Code

\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)``; `[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
`lr_tuned_wdb`` ``<-`` ``tune``::`[`fit_resamples`](https://tune.tidymodels.org/reference/fit_resamples.html)`(``lr_wflow_up``, `\
`                                  resamples ``=`` ``cv``,`\
`                                  metrics ``=`` ``metricas``,`\
`                                  control ``=`` ``tune``::`[`control_resamples`](https://tune.tidymodels.org/reference/control_grid.html)`(``save_pred ``=`` ``T``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

###### 5.6.2.2.3 Generalized Additive Model

Code

\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)``; `[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
`gam_tuned_wdb`` ``<-`` ``tune``::`[`tune_bayes`](https://tune.tidymodels.org/reference/tune_bayes.html)`(``gam_wflow_up``, `\
`                                  resamples ``=`` ``cv``, `\
`                                  param_info ``=`` ``gam_pset``,`\
`                                  initial ``=`` ``15``,`\
`                                  iter ``=`` ``25``,`\
`                                  metrics ``=`` ``metricas``, `\
`                                  control ``=`` ``tune``::`[`control_bayes`](https://tune.tidymodels.org/reference/control_bayes.html)`(``allow_par ``=`` ``T``, save_pred ``=`` ``T``,`\
`                                                                no_improve ``=`` ``10``, verbose ``=`` ``FALSE``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

###### 5.6.2.2.4 Logistic Regresion ElasticNet

Code

\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
`lre_tuned_wdb`` ``<-`` ``tune``::`[`tune_bayes`](https://tune.tidymodels.org/reference/tune_bayes.html)`(``rle_wflow_up``, ``## Modelo`\
`                                  resamples ``=`` ``cv``, ``## Crossvalidation`\
`                                  param_info ``=`` ``lre_pset``, ``## mismo espacio de búsqueda`\
`                                  initial ``=`` ``15``,`\
`                                  iter ``=`` ``25``,`\
`                                  metrics ``=`` ``metricas``, ``## Metricas`\
`                                  control ``=`` ``tune``::`[`control_bayes`](https://tune.tidymodels.org/reference/control_bayes.html)`(``allow_par ``=`` ``T``, save_pred ``=`` ``T``,`\
`                                                                no_improve ``=`` ``10``, verbose ``=`` ``FALSE``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

###### 5.6.2.2.5 Multivariate Adaptative Regresion Splines (MARS)

Code

\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
`mars_tuned_wdb`` ``<-`` ``tune``::`[`tune_bayes`](https://tune.tidymodels.org/reference/tune_bayes.html)`(``mars_wflow_up``, ``## Modelo`\
`                                   resamples ``=`` ``cv``, ``## Crossvalidation`\
`                                   param_info ``=`` ``mars_pset``, ``## mismo espacio de búsqueda`\
`                                   initial ``=`` ``15``,`\
`                                   iter ``=`` ``25``,`\
`                                   metrics ``=`` ``metricas``, ``## Metricas`\
`                                   control ``=`` ``tune``::`[`control_bayes`](https://tune.tidymodels.org/reference/control_bayes.html)`(``allow_par ``=`` ``T``, save_pred ``=`` ``T``,`\
`                                                                 no_improve ``=`` ``10``, verbose ``=`` ``FALSE``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

###### 5.6.2.2.6 Naive Bayes

Code

\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
`nbay_tuned_wdb`` ``<-`` ``tune``::`[`tune_bayes`](https://tune.tidymodels.org/reference/tune_bayes.html)`(``nbay_wflow_up``, ``## Modelo`\
`                                   resamples ``=`` ``cv``, ``## Crossvalidation`\
`                                   param_info ``=`` ``nbay_pset``, ``## mismo espacio de búsqueda`\
`                                   initial ``=`` ``15``,`\
`                                   iter ``=`` ``25``,`\
`                                   metrics ``=`` ``metricas``, ``## Metricas`\
`                                   control ``=`` ``tune``::`[`control_bayes`](https://tune.tidymodels.org/reference/control_bayes.html)`(``allow_par ``=`` ``T``, `\
`                                                                 save_pred ``=`` ``T``,`\
`                                                                 no_improve ``=`` ``10``, `\
`                                                                 verbose ``=`` ``FALSE``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

###### 5.6.2.2.7 K Nearest Neighbor

Code

\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`kknn`](https://github.com/KlausVigo/kknn)`)`\
`knn_tuned_wdb`` ``<-`` ``tune``::`[`tune_bayes`](https://tune.tidymodels.org/reference/tune_bayes.html)`(``knn_wflow_up``, ``## Modelo`\
`                                  resamples ``=`` ``cv``, ``## Crossvalidation`\
`                                  param_info ``=`` ``knn_pset``, ``## mismo espacio de búsqueda`\
`                                  initial ``=`` ``15``,`\
`                                  iter ``=`` ``25``,`\
`                                  metrics ``=`` ``metricas``, ``## Metricas`\
`                                  control ``=`` ``tune``::`[`control_bayes`](https://tune.tidymodels.org/reference/control_bayes.html)`(``allow_par ``=`` ``T``, save_pred ``=`` ``T``,`\
`                                                                no_improve ``=`` ``10``, verbose ``=`` ``FALSE``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

###### 5.6.2.2.8 Decision Tree

Code

\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
`dt_tuned_wdb`` ``<-`` ``tune``::`[`tune_bayes`](https://tune.tidymodels.org/reference/tune_bayes.html)`(``dt_wflow_iw``, ``## Modelo`\
`                                 resamples ``=`` ``cv_iw``, ``## Crossvalidation`\
`                                 param_info ``=`` ``dt_pset``, ``## mismo espacio de búsqueda`\
`                                 initial ``=`` ``15``,`\
`                                 iter ``=`` ``25``,`\
`                                 metrics ``=`` ``metricas``, ``## Metricas`\
`                                 control ``=`` ``tune``::`[`control_bayes`](https://tune.tidymodels.org/reference/control_bayes.html)`(``allow_par ``=`` ``T``, save_pred ``=`` ``T``,`\
`                                                               no_improve ``=`` ``10``, verbose ``=`` ``FALSE``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

###### 5.6.2.2.9 Random Forest

Code

\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
`rf_tuned_wdb`` ``<-`` ``tune``::`[`tune_bayes`](https://tune.tidymodels.org/reference/tune_bayes.html)`(``rf_wflow_iw``, ``## Modelo`\
`                                 resamples ``=`` ``cv_iw``, ``## Crossvalidation`\
`                                 param_info ``=`` ``rf_pset``, ``## mismo espacio de búsqueda`\
`                                 initial ``=`` ``15``,`\
`                                 iter ``=`` ``25``,`\
`                                 metrics ``=`` ``metricas``, ``## Metricas`\
`                                 control ``=`` ``tune``::`[`control_bayes`](https://tune.tidymodels.org/reference/control_bayes.html)`(``allow_par ``=`` ``T``, save_pred ``=`` ``T``,`\
`                                                               no_improve ``=`` ``10``, verbose ``=`` ``FALSE``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

###### 5.6.2.2.10 LightGBM

Code

\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
`lgbm_tuned_wdb`` ``<-`` ``tune``::`[`tune_bayes`](https://tune.tidymodels.org/reference/tune_bayes.html)`(``lgbm_wflow_up``, ``## Modelo`\
`                                   resamples ``=`` ``cv``, ``## Crossvalidation`\
`                                   param_info ``=`` ``lgbm_pset``, ``## mismo espacio de búsqueda`\
`                                   initial ``=`` ``15``,`\
`                                   iter ``=`` ``25``,`\
`                                   metrics ``=`` ``metricas``, ``## Metricas`\
`                                   control ``=`` ``tune``::`[`control_bayes`](https://tune.tidymodels.org/reference/control_bayes.html)`(``allow_par ``=`` ``T``, save_pred ``=`` ``T``,`\
`                                                                 no_improve ``=`` ``10``, verbose ``=`` ``FALSE``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

###### 5.6.2.2.11 XGBoost

Code

\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
`xgb_tuned_wdb`` ``<-`` ``tune``::`[`tune_bayes`](https://tune.tidymodels.org/reference/tune_bayes.html)`(``xgb_wflow_iw``, ``## Modelo`\
`                                  resamples ``=`` ``cv_iw``, ``## Crossvalidation`\
`                                  param_info ``=`` ``xgb_pset``, ``## mismo espacio de búsqueda`\
`                                  initial ``=`` ``15``,`\
`                                  iter ``=`` ``25``,`\
`                                  metrics ``=`` ``metricas``, ``## Metricas`\
`                                  control ``=`` ``tune``::`[`control_bayes`](https://tune.tidymodels.org/reference/control_bayes.html)`(``allow_par ``=`` ``T``, save_pred ``=`` ``T``,`\
`                                                                no_improve ``=`` ``10``, verbose ``=`` ``FALSE``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

###### 5.6.2.2.12 Multilayer Perceptron (Neural Network)

Code

\
`tictoc``::`[`tic`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``12345``)`\
`mlp_tuned_wdb`` ``<-`` ``tune``::`[`tune_bayes`](https://tune.tidymodels.org/reference/tune_bayes.html)`(``mlp_wflow_up``, ``## Modelo`\
`                                  resamples ``=`` ``cv``, ``## Crossvalidation`\
`                                  param_info ``=`` ``mlp_pset``, ``## mismo espacio de búsqueda`\
`                                  initial ``=`` ``15``, ``## Puntos iniciales (space-filling)`\
`                                  iter ``=`` ``25``, ``## Iteraciones de optimización bayesiana`\
`                                  metrics ``=`` ``metricas``, ``## Metricas`\
`                                  control ``=`` ``tune``::`[`control_bayes`](https://tune.tidymodels.org/reference/control_bayes.html)`(``allow_par ``=`` ``T``,`\
`                                                                save_pred ``=`` ``T``,`\
`                                                                no_improve ``=`` ``10``,`\
`                                                                verbose ``=`` ``FALSE``)``)`\
`tictoc``::`[`toc`](https://rdrr.io/pkg/tictoc/man/tic.html)`(``)`

#### 5.6.3 Best Metrics

##### 5.6.3.1 MaxNet

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``maxnet_tuned``, `\
`                metric ``=`` ``'spec'``, n ``=`` ``10``)`

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``maxnet_tuned_wdb``, `\
`                metric ``=`` ``'spec'``, `\
`                n ``=`` ``10``)`

##### 5.6.3.2 Logistic Regresion

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``lr_tuned``)`

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``lr_tuned_wdb``)`

##### 5.6.3.3 Logistic Regresion with ElasticNet

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``lre_tuned``, metric ``=`` ``'spec'``, n ``=`` ``10``)`

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``lre_tuned_wdb``, metric ``=`` ``'spec'``, n ``=`` ``10``)`

##### 5.6.3.4 Generalized Additive Model

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``gam_tuned``, metric ``=`` ``'spec'``, n ``=`` ``10``)`

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``gam_tuned_wdb``, metric ``=`` ``'spec'``, n ``=`` ``10``)`

##### 5.6.3.5 Multivariate Adaptative Regresion Spline

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``mars_tuned``, metric ``=`` ``'spec'``, n ``=`` ``10``)`

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``mars_tuned_wdb``, metric ``=`` ``'spec'``, n ``=`` ``10``)`

##### 5.6.3.6 Naive Bayes

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``nbay_tuned``, metric ``=`` ``'spec'``, n ``=`` ``10``)`

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``nbay_tuned_wdb``, metric ``=`` ``'spec'``, n ``=`` ``10``)`

##### 5.6.3.7 K Nearest Neighbor

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``knn_tuned``, metric ``=`` ``'spec'``, n ``=`` ``10``)`

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``knn_tuned_wdb``, metric ``=`` ``'spec'``, n ``=`` ``10``)`

##### 5.6.3.8 Decision Tree

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``dt_tuned``, metric ``=`` ``'spec'``, n ``=`` ``10``)`

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``dt_tuned_wdb``, metric ``=`` ``'spec'``, n ``=`` ``10``)`

##### 5.6.3.9 Random Forest

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``rf_tuned``, metric ``=`` ``'spec'``, n ``=`` ``10``)`

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``rf_tuned_wdb``, metric ``=`` ``'spec'``, n ``=`` ``10``)`

##### 5.6.3.10 LightGBM

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``lgbm_tuned``, metric ``=`` ``'spec'``, n ``=`` ``10``)`

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``lgbm_tuned_wdb``, metric ``=`` ``'spec'``, n ``=`` ``10``)`

##### 5.6.3.11 XGBoost

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``xgb_tuned``, metric ``=`` ``'spec'``, n ``=`` ``10``)`

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``xgb_tuned_wdb``, metric ``=`` ``'spec'``, n ``=`` ``10``)`

##### 5.6.3.12 Multilayer Perceptron (Neural Network)

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``mlp_tuned``, metric ``=`` ``'spec'``, n ``=`` ``10``)`

Code

\
`tune``::`[`show_best`](https://tune.tidymodels.org/reference/show_best.html)`(``mlp_tuned_wdb``, metric ``=`` ``'spec'``, n ``=`` ``10``)`

## 6 Final Model

### 6.1 Defining the Best Hyperparameter Combination

In this workflow, the best hyperparameter combination was defined using
sensitivity, since the goal is to predict more accurately where *Ae.
aegypti* are present.

#### 6.1.1 MaxNet

Code

\
`maxnet_pars_fin`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``maxnet_tuned``, `\
`                                   metric ``=`` ``"sens"``)`\
`maxnet_pars_fin`

Code

\
`maxnet_pars_fin_wdb`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``maxnet_tuned_wdb``, `\
`                                         metric ``=`` ``"sens"``)`\
`maxnet_pars_fin_wdb`

#### 6.1.2 Logistic Regresion

Code

\
`lr_pars_fin`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``lr_tuned``, `\
`                                   metric ``=`` ``"sens"``)`\
`lr_pars_fin`

Code

\
`lr_pars_fin_wdb`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``lr_tuned_wdb``, `\
`                                   metric ``=`` ``"sens"``)`\
`lr_pars_fin_wdb`

#### 6.1.3 Logistic Regresion ElasticNet

Code

\
`lre_pars_fin`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``lre_tuned``, `\
`                                   metric ``=`` ``"sens"``)`\
`lre_pars_fin`

Code

\
`lre_pars_fin_wdb`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``lre_tuned_wdb``, `\
`                                   metric ``=`` ``"sens"``)`\
`lre_pars_fin_wdb`

#### 6.1.4 Generalized Additive Model

Code

\
`gam_pars_fin`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``gam_tuned``, `\
`                                   metric ``=`` ``"sens"``)`\
`gam_pars_fin`

Code

\
`gam_pars_fin_wdb`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``gam_tuned_wdb``, `\
`                                   metric ``=`` ``"sens"``)`\
`gam_pars_fin_wdb`

#### 6.1.5 Multivariate Adaptative Regresion Splines (MARS)

Code

\
`mars_pars_fin`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``mars_tuned``, `\
`                                   metric ``=`` ``"sens"``)`\
`mars_pars_fin`

Code

\
`mars_pars_fin_wdb`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``mars_tuned_wdb``, `\
`                                   metric ``=`` ``"sens"``)`\
`mars_pars_fin_wdb`

#### 6.1.6 Naive Bayes

Code

\
`nbay_pars_fin`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``nbay_tuned``, `\
`                                   metric ``=`` ``"sens"``)`\
`nbay_pars_fin`

Code

\
`nbay_pars_fin_wdb`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``nbay_tuned_wdb``, `\
`                                   metric ``=`` ``"sens"``)`\
`nbay_pars_fin_wdb`

#### 6.1.7 K Nearest Neighbor

Code

\
`knn_pars_fin`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``knn_tuned``, `\
`                                   metric ``=`` ``"sens"``)`\
`knn_pars_fin`

Code

\
`knn_pars_fin_wdb`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``knn_tuned_wdb``, `\
`                                   metric ``=`` ``"sens"``)`\
`knn_pars_fin_wdb`

#### 6.1.8 Decision Tree

Code

\
`dt_pars_fin`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``dt_tuned``, `\
`                                 metric ``=`` ``"sens"``)`\
`dt_pars_fin`

Code

\
`dt_pars_fin_wdb`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``dt_tuned_wdb``, `\
`                                 metric ``=`` ``"sens"``)`\
`dt_pars_fin_wdb`

#### 6.1.9 Random Forest

Code

\
`rf_pars_fin`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``rf_tuned``, `\
`                                 metric ``=`` ``"sens"``)`\
`rf_pars_fin`

Code

\
`rf_pars_fin_wdb`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``rf_tuned_wdb``, `\
`                                     metric ``=`` ``"sens"``)`\
`rf_pars_fin_wdb`

#### 6.1.10 LightGBM

Code

\
`lgbm_pars_fin`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``lgbm_tuned``, `\
`                                   metric ``=`` ``"sens"``)`\
`lgbm_pars_fin`

Code

\
`lgbm_pars_fin_wdb`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``lgbm_tuned_wdb``, `\
`                                   metric ``=`` ``"sens"``)`\
`lgbm_pars_fin_wdb`

#### 6.1.11 XGBoost

Code

\
`xgb_pars_fin`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``xgb_tuned``, `\
`                                   metric ``=`` ``"sens"``)`\
`xgb_pars_fin`

Code

\
`xgb_pars_fin_wdb`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``xgb_tuned_wdb``, `\
`                                   metric ``=`` ``"sens"``)`\
`xgb_pars_fin_wdb`

#### 6.1.12 Multilayer Perceptron (Neural Network)

Code

\
`mlp_pars_fin`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``mlp_tuned``, `\
`                                   metric ``=`` ``"sens"``)`\
`mlp_pars_fin`

Code

\
`mlp_pars_fin_wdb`` ``<-`` ``tune``::`[`select_best`](https://tune.tidymodels.org/reference/show_best.html)`(``mlp_tuned_wdb``, `\
`                                   metric ``=`` ``"sens"``)`\
`mlp_pars_fin_wdb`

### 6.2 Finalize (assign values to tunable parameters) the workflow

#### 6.2.1 Maxnet

Code

\
`maxnet_wflow_fin`` ``<-`` ``maxnet_wflow`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``maxnet_pars_fin``)`\
`maxnet_wflow_fin`

Code

\
`maxnet_wflow_fin_wdb`` ``<-`` ``maxnet_wflow_up`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``maxnet_pars_fin_wdb``)`\
`maxnet_wflow_fin_wdb`

#### 6.2.2 Logistic Regresion

Code

\
`lr_wflow_fin`` ``<-`` ``lr_wflow`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``lr_pars_fin``)`\
`lr_wflow_fin`

Code

\
`lr_wflow_fin_wdb`` ``<-`` ``lr_wflow_up`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``lr_pars_fin_wdb``)`\
`lr_wflow_fin_wdb`

#### 6.2.3 Generalized Additive Model

Code

\
`gam_wflow_fin`` ``<-`` ``gam_wflow`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``gam_pars_fin``)`\
`gam_wflow_fin`

Code

\
`gam_wflow_fin_wdb`` ``<-`` ``gam_wflow_up`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``gam_pars_fin_wdb``)`\
`gam_wflow_fin_wdb`

#### 6.2.4 Logistic Regresion ElasticNet

Code

\
`lre_wflow_fin`` ``<-`` ``rle_wflow`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``lre_pars_fin``)`\
`lre_wflow_fin`

Code

\
`lre_wflow_fin_wdb`` ``<-`` ``rle_wflow_up`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``lre_pars_fin_wdb``)`\
`lre_wflow_fin_wdb`

#### 6.2.5 Multivariate Adaptative Regresion Splines (MARS)

Code

\
`mars_wflow_fin`` ``<-`` ``mars_wflow`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``mars_pars_fin``)`\
`mars_wflow_fin`

Code

\
`mars_wflow_fin_wdb`` ``<-`` ``mars_wflow_up`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``mars_pars_fin_wdb``)`\
`mars_wflow_fin_wdb`

#### 6.2.6 Naive Bayes

Code

\
`nbay_wflow_fin`` ``<-`` ``nbay_wflow`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``nbay_pars_fin``)`\
`nbay_wflow_fin`

Code

\
`nbay_wflow_fin_wdb`` ``<-`` ``nbay_wflow_up`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``nbay_pars_fin_wdb``)`\
`nbay_wflow_fin_wdb`

#### 6.2.7 K Nearest Neighbor

Code

\
`knn_wflow_fin`` ``<-`` ``knn_wflow`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``knn_pars_fin``)`\
`knn_wflow_fin`

Code

\
`knn_wflow_fin_wdb`` ``<-`` ``knn_wflow_up`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``knn_pars_fin_wdb``)`\
`knn_wflow_fin_wdb`

#### 6.2.8 Decision Tree

Code

\
`dt_wflow_fin`` ``<-`` ``dt_wflow`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``dt_pars_fin``)`\
`dt_wflow_fin`

Code

\
`dt_wflow_fin_wdb`` ``<-`` ``dt_wflow_iw`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``dt_pars_fin_wdb``)`\
`dt_wflow_fin_wdb`

#### 6.2.9 Random Forest

Code

\
`rf_wflow_fin`` ``<-`` ``rf_wflow`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``rf_pars_fin``)`\
`rf_wflow_fin`

Code

\
`rf_wflow_fin_wdb`` ``<-`` ``rf_wflow_iw`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``rf_pars_fin_wdb``)`\
`rf_wflow_fin_wdb`

#### 6.2.10 LightGBM

Code

\
`lgbm_wflow_fin`` ``<-`` ``lgbm_wflow`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``lgbm_pars_fin``)`\
`lgbm_wflow_fin`

Code

\
`lgbm_wflow_fin_wdb`` ``<-`` ``lgbm_wflow_up`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``lgbm_pars_fin_wdb``)`\
`lgbm_wflow_fin_wdb`

#### 6.2.11 XGBoost

Code

\
`xgb_wflow_fin`` ``<-`` ``xgb_wflow`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``xgb_pars_fin``)`\
`xgb_wflow_fin`

Code

\
`xgb_wflow_fin_wdb`` ``<-`` ``xgb_wflow_iw`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``xgb_pars_fin_wdb``)`\
`xgb_wflow_fin_wdb`

#### 6.2.12 Multilayer Perceptron (Neural Network)

Code

\
`mlp_wflow_fin`` ``<-`` ``mlp_wflow`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``mlp_pars_fin``)`\
`mlp_wflow_fin`

Code

\
`mlp_wflow_fin_wdb`` ``<-`` ``mlp_wflow_up`` ``|>`\
`    ``tune``::`[`finalize_workflow`](https://tune.tidymodels.org/reference/finalize_model.html)`(``mlp_pars_fin_wdb``)`\
`mlp_wflow_fin_wdb`

### 6.3 Train the final model

#### 6.3.1 MaxNet

Code

\
`maxnet_fitted`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``maxnet_wflow_fin``, ``train``)`\
`maxnet_fitted`

Code

\
`maxnet_fitted_wdb`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``maxnet_wflow_fin_wdb``, ``train``)`\
`maxnet_fitted_wdb`

#### 6.3.2 Logistic Regresion

Code

\
`lr_fitted`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``lr_wflow_fin``, ``train``)`\
`lr_fitted`

Code

\
`lr_fitted_wdb`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``lr_wflow_fin_wdb``, ``train``)`\
`lr_fitted_wdb`

#### 6.3.3 Logistic Regresion ElasticNet

Code

\
`lre_fitted`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``lre_wflow_fin``, ``train``)`\
`lre_fitted`

Code

\
`lre_fitted_wdb`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``lre_wflow_fin_wdb``, ``train``)`\
`lre_fitted_wdb`

#### 6.3.4 Generalized Additive Model

Code

\
`gam_fitted`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``gam_wflow_fin``, ``train``)`\
`gam_fitted`

Code

\
`gam_fitted_wdb`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``gam_wflow_fin_wdb``, ``train``)`\
`gam_fitted_wdb`

#### 6.3.5 Multivariate Adaptative Regresion Splines (MARS)

Code

\
`mars_fitted`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``mars_wflow_fin``, ``train``)`\
`mars_fitted`

Code

\
`mars_fitted_wdb`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``mars_wflow_fin_wdb``, ``train``)`\
`mars_fitted_wdb`

#### 6.3.6 Naive Bayes

Code

\
`nbay_fitted`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``nbay_wflow_fin``, ``train``)`\
`nbay_fitted`

Code

\
`nbay_fitted_wdb`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``nbay_wflow_fin_wdb``, ``train``)`\
`nbay_fitted_wdb`

#### 6.3.7 K Nearest Neighbor

Code

\
`knn_fitted`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``knn_wflow_fin``, ``train``)`\
`knn_fitted`

Code

\
`knn_fitted_wdb`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``knn_wflow_fin_wdb``, ``train``)`\
`knn_fitted_wdb`

#### 6.3.8 Decision Tree

Code

\
`dt_fitted`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``dt_wflow_fin``, ``train_iw``)`\
`dt_fitted`

Code

\
`dt_fitted_wdb`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``dt_wflow_fin_wdb``, ``train_iw``)`\
`dt_fitted_wdb`

#### 6.3.9 Random Forest

Code

\
`rf_fitted`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``rf_wflow_fin``, ``train_iw``)`\
`rf_fitted`

Code

\
`rf_fitted_wdb`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``rf_wflow_fin_wdb``, ``train_iw``)`\
`rf_fitted_wdb`

#### 6.3.10 LightGBM

Code

\
`lgbm_fitted`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``lgbm_wflow_fin``, ``train``)`\
`lgbm_fitted`

Code

\
`lgbm_fitted_wdb`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``lgbm_wflow_fin_wdb``, ``train``)`\
`lgbm_fitted_wdb`

#### 6.3.11 XGBoost

Code

\
`xgb_fitted`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``xgb_wflow_fin``, ``train_iw``)`\
`xgb_fitted`

Code

\
`xgb_fitted_wdb`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``xgb_wflow_fin_wdb``, ``train_iw``)`\
`xgb_fitted_wdb`

#### 6.3.12 Multilayer Perceptron (Neural Network)

Code

\
`mlp_fitted`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``mlp_wflow_fin``, ``train``)`\
`mlp_fitted`

Code

\
`mlp_fitted_wdb`` ``<-`` `[`fit`](https://generics.r-lib.org/reference/fit.html)`(``mlp_wflow_fin_wdb``, ``train``)`\
`mlp_fitted_wdb`

### 6.4 Evaluate the model

#### 6.4.1 MaxNet

##### 6.4.1.1 Internal

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              ml ``=`` ``maxnet_fitted``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"MaxNet"``,`\
`              metrics_data ``=`` ``FALSE``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``maxnet_fitted_wdb``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Logistic Regresion ElasticNet (WDB)"``)`

##### 6.4.1.2 External 2025

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``maxnet_fitted``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"MaxNet 2017-2024 versus 2025"``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=``  ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``maxnet_fitted_wdb``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"MaxNet 2017-2024 (WDB) versus 2025"``)`

#### 6.4.2 Logistic Regresion

##### 6.4.2.1 Internal

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``lr_fitted``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Logistic Regresion"``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``lr_fitted_wdb``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Logistic Regresion (WDB)"``)`

##### 6.4.2.2 External 2025

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``lr_fitted``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Logistic Regresion 2017-2024 versus 2025"``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``lr_fitted_wdb``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Logistic Regresion 2017-2024 (WDB) versus 2025"``)`

#### 6.4.3 Logistic Regresion ElasticNet

##### 6.4.3.1 Internal

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``lre_fitted``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Logistic Regresion ElasticNet"``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``lre_fitted_wdb``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Logistic Regresion ElasticNet (WDB)"``)`

##### 6.4.3.2 External 2025

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``lre_fitted``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"LR ElasticNet 2017-2024 versus 2025"``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``lre_fitted_wdb``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"LR ElasticNet 2017-2024 (WDB) versus 2025"``)`

#### 6.4.4 Generalized Additive Model

##### 6.4.4.1 Internal

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``gam_fitted``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Generalized Additive Model"``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``gam_fitted_wdb``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``" Generalized Additive Model (WDB)"``)`

##### 6.4.4.2 External 2025

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``gam_fitted``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Generalized Additive Model 2017-2024 versus 2025"``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``gam_fitted_wdb``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Generalized Additive Model 2017-2024 (WDB) versus 2025"``)`

#### 6.4.5 Multivariate Adaptative Regresion Splines (MARS)

##### 6.4.5.1 Internal

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``mars_fitted``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Multivariate Adaptative Regresion Splines (MARS)"``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``mars_fitted_wdb``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Multivariate Adaptative Regresion Splines (MARS) WDB"``)`

##### 6.4.5.2 External 2025

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``mars_fitted``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"MARS 2017-2024 versus 2025"``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``mars_fitted_wdb``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"MARS 2017-2024 (WDB) versus 2025"``)`

#### 6.4.6 Naive Bayes

##### 6.4.6.1 Internal

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``nbay_fitted``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Naive Bayes"``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``nbay_fitted_wdb``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Naive Bayes (wdb)"``)`

##### 6.4.6.2 External 2025

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``nbay_fitted``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Naive Bayes 2017-2024 versus 2025"``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``nbay_fitted_wdb``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Naive Bayes 2017-2024 (WDB) versus 2025"``)`

#### 6.4.7 K Nearest Neighbor

##### 6.4.7.1 Internal

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``knn_fitted``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"K Nearest Neighbor"``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``knn_fitted_wdb``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"K Nearest Neighbor (wdb)"``)`

##### 6.4.7.2 External 2025

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``knn_fitted``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"K Nearest Neighbor 2017-2024 versus 2025"``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``knn_fitted_wdb``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"K Nearest Neighbor 2017-2024 (WDB) versus 2025"``)`

#### 6.4.8 Decision Tree

##### 6.4.8.1 Internal

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``dt_fitted``,`\
`              train ``=`` ``train_iw``,`\
`              ml_title ``=`` ``"Decision Tree"``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``dt_fitted_wdb``,`\
`              train ``=`` ``train_iw``,`\
`              ml_title ``=`` ``"Decision Tree (wdb)"``)`

##### 6.4.8.2 External 2025

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``dt_fitted``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Decision Tree 2017-2024 versus 2025"``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``dt_fitted_wdb``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Decision Tree 2017-2024 (WDB) versus 2025"``)`

#### 6.4.9 Random Forest

##### 6.4.9.1 Internal

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``rf_fitted``,`\
`              train ``=`` ``train_iw``,`\
`              ml_title ``=`` ``"Random_Forest"``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``rf_fitted_wdb``,`\
`              train ``=`` ``train_iw``,`\
`              ml_title ``=`` ``"Random_Forest (wdb)"``)`

##### 6.4.9.2 External 2025

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``rf_fitted``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Random Forest 2017-2024 versus 2025"``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``rf_fitted_wdb``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Random Forest 2017-2024 (WDB) versus 2025"``)`

#### 6.4.10 LightGBM

##### 6.4.10.1 Internal

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``lgbm_fitted``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"LigthGBM"``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``lgbm_fitted_wdb``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"LigthGBM (wdb)"``)`

##### 6.4.10.2 External 2025

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``lgbm_fitted``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"LigthGBM 2017-2024 versus 2025"``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``lgbm_fitted_wdb``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"LigthGBM 2017-2024 (WDB) versus 2025"``)`

#### 6.4.11 XGBoost

##### 6.4.11.1 Internal

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``xgb_fitted``,`\
`              train ``=`` ``train_iw``,`\
`              ml_title ``=`` ``"XGBoost"``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``xgb_fitted_wdb``,`\
`              train ``=`` ``train_iw``,`\
`              ml_title ``=`` ``"XGBoost (wdb)"``)`

##### 6.4.11.2 External 2025

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``xgb_fitted``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"XGBoost 2017-2024 versus 2025"``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``xgb_fitted_wdb``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"XGBoost 2017-2024 (WDB) versus 2025"``)`

#### 6.4.12 Multilayer Perceptron (Neural Network)

##### 6.4.12.1 Internal

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``mlp_fitted``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Multilayer Perceptron (Neural Network)"``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``test``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``mlp_fitted_wdb``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Multilayer Perceptron (Neural Network) (WDB)"``)`

##### 6.4.12.2 External 2025

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``mlp_fitted``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Neural Network 2017-2024 versus 2025"``)`

Code

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`magrittr`](https://magrittr.tidyverse.org)`)`\
\
\
[`metrics_class`](https://fdzul.github.io/dengueriskcdmx/reference/metrics_class.md)`(``test ``=`` ``data_2025``,`\
`              metrics_data ``=`` ``FALSE``,`\
`              ml ``=`` ``mlp_fitted_wdb``,`\
`              train ``=`` ``train``,`\
`              ml_title ``=`` ``"Neural Network 2017-2024 (WDB) versus 2025"``)`

### 6.5 Stop the parallelization

Code

\
`parallel``::`[`stopCluster`](https://rdrr.io/r/parallel/makeCluster.html)`(``cl``)`

## 7 Youden thresholds and fold metrics (out-of-fold)

Code

\
`# Umbral de Youden por modelo con las predicciones fuera de muestra de la CV`\
`# (nunca con 2025). Se calcula aqui porque los objetos *_tuned no se guardan.`\
`youden_threshold`` ``<-`` ``function``(``tuned``, ``pars_fin`` ``=`` ``NULL``, ``pos`` ``=`` ``"presence"``, ``n_grid`` ``=`` ``501``)`` ``{`\
`  ``preds`` ``<-`` ``if`` ``(`[`is.null`](https://rdrr.io/r/base/NULL.html)`(``pars_fin``)``)`` ``tune``::`[`collect_predictions`](https://tune.tidymodels.org/reference/collect_predictions.html)`(``tuned``)`` ``else`\
`    ``tune``::`[`collect_predictions`](https://tune.tidymodels.org/reference/collect_predictions.html)`(``tuned``, parameters ``=`` ``pars_fin``)`\
`  ``prob`` ``<-`` ``preds``[[`[`paste0`](https://rdrr.io/r/base/paste.html)`(``".pred_"``, ``pos``)``]``]`\
`  ``y``    ``<-`` `[`as.integer`](https://rdrr.io/r/base/integer.html)`(`[`as.character`](https://rdrr.io/r/base/character.html)`(``preds``$``class``)`` ``==`` ``pos``)`\
`  ``grid`` ``<-`` `[`unique`](https://rspatial.github.io/terra/reference/unique.html)`(``stats``::`[`quantile`](https://rdrr.io/r/stats/quantile.html)`(``prob``, probs ``=`` `[`seq`](https://rdrr.io/r/base/seq.html)`(``0``, ``1``, length.out ``=`` ``n_grid``)``, names ``=`` ``FALSE``)``)`\
`  ``j`` ``<-`` `[`vapply`](https://rdrr.io/r/base/lapply.html)`(``grid``, ``function``(``th``)`` ``{`\
`    ``pred`` ``<-`` ``prob`` ``>=`` ``th`\
`    `[`mean`](https://rspatial.github.io/terra/reference/summarize-generics.html)`(``pred``[``y`` ``==`` ``1``]``)`` ``+`` `[`mean`](https://rspatial.github.io/terra/reference/summarize-generics.html)`(``!``pred``[``y`` ``==`` ``0``]``)`` ``-`` ``1`\
`  ``}``, `[`numeric`](https://rdrr.io/r/base/numeric.html)`(``1``)``)`\
`  ``stats``::`[`median`](https://rdrr.io/r/stats/median.html)`(``grid``[``j`` ``>=`` `[`max`](https://rdrr.io/r/base/Extremes.html)`(``j``)`` ``-`` ``1e-9``]``)`\
`}`\
\
`metricas_cv_fold`` ``<-`` ``function``(``tuned``, ``pars_fin`` ``=`` ``NULL``, ``ml_title``, ``threshold`` ``=`` ``NULL``, ``pos`` ``=`` ``"presence"``)`` ``{`\
`  ``preds`` ``<-`` ``if`` ``(`[`is.null`](https://rdrr.io/r/base/NULL.html)`(``pars_fin``)``)`` ``tune``::`[`collect_predictions`](https://tune.tidymodels.org/reference/collect_predictions.html)`(``tuned``)`` ``else`\
`    ``tune``::`[`collect_predictions`](https://tune.tidymodels.org/reference/collect_predictions.html)`(``tuned``, parameters ``=`` ``pars_fin``)`\
`  ``id_cols`` ``<-`` `[`intersect`](https://generics.r-lib.org/reference/setops.html)`(`[`c`](https://rdrr.io/r/base/c.html)`(``"id"``, ``"id2"``)``, `[`names`](https://rspatial.github.io/terra/reference/names.html)`(``preds``)``)`\
`  ``preds`` ``|>`\
`    ``dplyr``::`[`group_by`](https://dplyr.tidyverse.org/reference/group_by.html)`(``dplyr``::`[`across`](https://dplyr.tidyverse.org/reference/across.html)`(``dplyr``::`[`all_of`](https://tidyselect.r-lib.org/reference/all_of.html)`(``id_cols``)``)``)`` ``|>`\
`    ``dplyr``::`[`group_modify`](https://dplyr.tidyverse.org/reference/group_map.html)`(``~`` ``{`\
`      ``prob`` ``<-`` ``.x``[[`[`paste0`](https://rdrr.io/r/base/paste.html)`(``".pred_"``, ``pos``)``]``]`\
`      ``y``    ``<-`` `[`as.character`](https://rdrr.io/r/base/character.html)`(``.x``$``class``)`` ``==`` ``pos`\
`      ``auc``  ``<-`` ``yardstick``::`[`roc_auc_vec`](https://yardstick.tidymodels.org/reference/roc_auc.html)`(``.x``$``class``, ``prob``, event_level ``=`` ``"first"``)`\
`      ``s05``  ``<-`` `[`mean`](https://rspatial.github.io/terra/reference/summarize-generics.html)`(``prob``[``y``]`` ``>=`` ``0.5``)``; ``e05`` ``<-`` `[`mean`](https://rspatial.github.io/terra/reference/summarize-generics.html)`(``prob``[``!``y``]`` ``<`` ``0.5``)`\
`      ``out``  ``<-`` ``tibble``::`[`tibble`](https://tibble.tidyverse.org/reference/tibble.html)`(``.metric ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"auc"``, ``"sens_0.5"``, ``"spec_0.5"``, ``"TSS_0.5"``)``,`\
`                             .estimate ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``auc``, ``s05``, ``e05``, ``s05`` ``+`` ``e05`` ``-`` ``1``)``)`\
`      ``if`` ``(``!`[`is.null`](https://rdrr.io/r/base/NULL.html)`(``threshold``)``)`` ``{`\
`        ``sy`` ``<-`` `[`mean`](https://rspatial.github.io/terra/reference/summarize-generics.html)`(``prob``[``y``]`` ``>=`` ``threshold``)``; ``ey`` ``<-`` `[`mean`](https://rspatial.github.io/terra/reference/summarize-generics.html)`(``prob``[``!``y``]`` ``<`` ``threshold``)`\
`        ``out`` ``<-`` ``dplyr``::`[`bind_rows`](https://dplyr.tidyverse.org/reference/bind_rows.html)`(``out``, ``tibble``::`[`tibble`](https://tibble.tidyverse.org/reference/tibble.html)`(`\
`          .metric ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"sens_youden"``, ``"spec_youden"``, ``"TSS_youden"``)``,`\
`          .estimate ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``sy``, ``ey``, ``sy`` ``+`` ``ey`` ``-`` ``1``)``)``)`\
`      ``}`\
`      ``out`\
`    ``}``)`` ``|>`\
`    ``dplyr``::`[`ungroup`](https://dplyr.tidyverse.org/reference/group_by.html)`(``)`` ``|>`\
`    ``dplyr``::`[`mutate`](https://dplyr.tidyverse.org/reference/mutate.html)`(``modelo ``=`` ``ml_title``, umbral ``=`` ``if`` ``(`[`is.null`](https://rdrr.io/r/base/NULL.html)`(``threshold``)``)`` ``NA_real_`` ``else`` ``threshold``)`\
`}`\
\
`tuned_models`` ``<-`` `[`list`](https://rdrr.io/r/base/list.html)`(`\
`  ``"MaxNet"``                    ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``maxnet_tuned``, pars ``=`` ``maxnet_pars_fin``)``,`\
`  ``"MaxNet (wdb)"``              ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``maxnet_tuned_wdb``, pars ``=`` ``maxnet_pars_fin_wdb``)``,`\
`  ``"Logistic Regression"``       ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``lr_tuned``, pars ``=`` ``NULL``)``,`\
`  ``"Logistic Regression (wdb)"`` ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``lr_tuned_wdb``, pars ``=`` ``NULL``)``,`\
`  ``"LRE"``                       ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``lre_tuned``, pars ``=`` ``lre_pars_fin``)``,`\
`  ``"LRE (wdb)"``                 ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``lre_tuned_wdb``, pars ``=`` ``lre_pars_fin_wdb``)``,`\
`  ``"GAM"``                       ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``gam_tuned``, pars ``=`` ``gam_pars_fin``)``,`\
`  ``"GAM (wdb)"``                 ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``gam_tuned_wdb``, pars ``=`` ``gam_pars_fin_wdb``)``,`\
`  ``"MARS"``                      ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``mars_tuned``, pars ``=`` ``mars_pars_fin``)``,`\
`  ``"MARS (wdb)"``                ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``mars_tuned_wdb``, pars ``=`` ``mars_pars_fin_wdb``)``,`\
`  ``"Naive Bayes"``               ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``nbay_tuned``, pars ``=`` ``nbay_pars_fin``)``,`\
`  ``"Naive Bayes (wdb)"``         ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``nbay_tuned_wdb``, pars ``=`` ``nbay_pars_fin_wdb``)``,`\
`  ``"KNN"``                       ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``knn_tuned``, pars ``=`` ``knn_pars_fin``)``,`\
`  ``"KNN (wdb)"``                 ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``knn_tuned_wdb``, pars ``=`` ``knn_pars_fin_wdb``)``,`\
`  ``"Decision Tree"``             ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``dt_tuned``, pars ``=`` ``dt_pars_fin``)``,`\
`  ``"Decision Tree (wdb)"``       ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``dt_tuned_wdb``, pars ``=`` ``dt_pars_fin_wdb``)``,`\
`  ``"Random Forest"``             ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``rf_tuned``, pars ``=`` ``rf_pars_fin``)``,`\
`  ``"Random Forest (wdb)"``       ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``rf_tuned_wdb``, pars ``=`` ``rf_pars_fin_wdb``)``,`\
`  ``"LightGBM"``                  ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``lgbm_tuned``, pars ``=`` ``lgbm_pars_fin``)``,`\
`  ``"LightGBM (wdb)"``            ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``lgbm_tuned_wdb``, pars ``=`` ``lgbm_pars_fin_wdb``)``,`\
`  ``"XGBoost"``                   ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``xgb_tuned``, pars ``=`` ``xgb_pars_fin``)``,`\
`  ``"XGBoost (wdb)"``             ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``xgb_tuned_wdb``, pars ``=`` ``xgb_pars_fin_wdb``)``,`\
`  ``"MLP"``                       ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``mlp_tuned``, pars ``=`` ``mlp_pars_fin``)``,`\
`  ``"MLP (wdb)"``                 ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tuned ``=`` ``mlp_tuned_wdb``, pars ``=`` ``mlp_pars_fin_wdb``)`\
`)`\
\
`# Un modelo que falle no detiene al resto (queda NA)`\
`umbrales`` ``<-`` ``purrr``::`[`map_dbl`](https://purrr.tidyverse.org/reference/map.html)`(``tuned_models``, ``function``(``x``)`\
`  `[`tryCatch`](https://rdrr.io/r/base/conditions.html)`(``youden_threshold``(``x``$``tuned``, ``x``$``pars``)``, error ``=`` ``function``(``e``)`` ``NA_real_``)``)`\
`umbrales`\
\
`metricas_cv_long`` ``<-`` ``purrr``::`[`imap_dfr`](https://purrr.tidyverse.org/reference/map_dfr.html)`(``tuned_models``, ``function``(``x``, ``nombre``)`\
`  `[`tryCatch`](https://rdrr.io/r/base/conditions.html)`(``metricas_cv_fold``(``x``$``tuned``, ``x``$``pars``, ``nombre``,`\
`                            threshold ``=`` ``if`` ``(`[`is.na`](https://rdrr.io/r/base/NA.html)`(``umbrales``[[``nombre``]``]``)``)`` ``NULL`` ``else`` ``umbrales``[[``nombre``]``]``)``,`\
`           error ``=`` ``function``(``e``)`` ``NULL``)``)`

Code

\
`ensemble_models`` ``<-`` `[`list`](https://rdrr.io/r/base/list.html)`(`\
`  ``"MaxNet"``                     ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``maxnet_wflow_fin``,     data ``=`` ``train``)``,`\
`  ``"MaxNet (wdb)"``                ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``maxnet_wflow_fin_wdb``, data ``=`` ``train``)``,`\
`  ``"Logistic Regression"``         ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``lr_wflow``,             data ``=`` ``train``)``,`\
`  ``"Logistic Regression (wdb)"``   ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``lr_wflow_up``,          data ``=`` ``train``)``,`\
`  ``"LRE"``                         ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``lre_wflow_fin``,        data ``=`` ``train``)``,`\
`  ``"LRE (wdb)"``                   ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``lre_wflow_fin_wdb``,    data ``=`` ``train``)``,`\
`  ``"GAM"``                         ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``gam_wflow_fin``,        data ``=`` ``train``)``,`\
`  ``"GAM (wdb)"``                   ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``gam_wflow_fin_wdb``,    data ``=`` ``train``)``,`\
`  ``"MARS"``                        ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``mars_wflow_fin``,       data ``=`` ``train``)``,`\
`  ``"MARS (wdb)"``                  ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``mars_wflow_fin_wdb``,   data ``=`` ``train``)``,`\
`  ``"Naive Bayes"``                 ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``nbay_wflow_fin``,       data ``=`` ``train``)``,`\
`  ``"Naive Bayes (wdb)"``           ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``nbay_wflow_fin_wdb``,   data ``=`` ``train``)``,`\
`  ``"KNN"``                         ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``knn_wflow_fin``,        data ``=`` ``train``)``,`\
`  ``"KNN (wdb)"``                   ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``knn_wflow_fin_wdb``,    data ``=`` ``train``)``,`\
`  ``"Decision Tree"``               ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``dt_wflow_fin``,         data ``=`` ``train``)``,`\
`  ``"Decision Tree (wdb)"``         ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``dt_wflow_fin_wdb``,     data ``=`` ``train_iw``)``,`\
`  ``"Random Forest"``               ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``rf_wflow_fin``,         data ``=`` ``train``)``,`\
`  ``"Random Forest (wdb)"``         ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``rf_wflow_fin_wdb``,     data ``=`` ``train_iw``)``,`\
`  ``"LightGBM"``                    ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``lgbm_wflow_fin``,       data ``=`` ``train``)``,`\
`  ``"LightGBM (wdb)"``              ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``lgbm_wflow_fin_wdb``,   data ``=`` ``train``)``,`\
`  ``"XGBoost"``                     ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``xgb_wflow_fin``,        data ``=`` ``train``)``,`\
`  ``"XGBoost (wdb)"``               ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``xgb_wflow_fin_wdb``,    data ``=`` ``train_iw``)``,`\
`  ``"MLP"``                         ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``mlp_wflow_fin``,        data ``=`` ``train``)``,`\
`  ``"MLP (wdb)"``                   ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``wflow ``=`` ``mlp_wflow_fin_wdb``,    data ``=`` ``train``)`\
`)`

## 8 Session Info

Code

\
`sessioninfo``::`[`session_info`](https://sessioninfo.r-lib.org/reference/session_info.html)`(``)`
