# Habitat Suitability of Aedes aegypti

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`dengueriskcdmx`](https://github.com/fdzul/dengueriskcdmx)`)`\
`#> Loading required package: sf`\
`#> Warning: package 'sf' was built under R version 4.6.1`\
`#> Linking to GEOS 3.13.0, GDAL 3.8.5, PROJ 9.5.1; sf_use_s2() is TRUE`

## Step 1. load the pkgs

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`terra`](https://rspatial.org/)`)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`tidyterra`](https://dieghernan.github.io/tidyterra/)`)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`mapgl`](https://walker-data.com/mapgl/)`)`

## Step 2. load the aedes aegypti prediction layer

\
`pred`` ``<-`` ``dengueriskcdmx``::`[`ae_raster`](https://fdzul.github.io/dengueriskcdmx/reference/ae_raster.md)`(``layer ``=`` ``"aedes"``)`

## Step 3. load the area of interest layers

\
`aoi`` ``<-`` ``dengueriskcdmx``::`[`aoi`](https://fdzul.github.io/dengueriskcdmx/reference/aoi.md)\
`cdmx`` ``<-`` ``rgeomex``::`[`AGEM_inegi19_mx`](https://fdzul.github.io/rgeomex/reference/AGEM_inegi19_mx.html)` ``|>`\
`    ``dplyr``::`[`filter`](https://dplyr.tidyverse.org/reference/filter.html)`(``CVE_ENT`` ``==`` ``"09"``)`` ``|>`\
`    ``dplyr``::`[`select`](https://dplyr.tidyverse.org/reference/select.html)`(``-``NOMGEO``)`

## Step 4. map the aedes aegypti prediction

\
`mapgl``::`[`maplibre_view`](https://walker-data.com/mapgl/reference/maplibre_view.html)`(``pred``, `\
`                     palette ``=`` ``viridis``::`[`turbo`](https://sjmgarnier.github.io/viridisLite/reference/viridis.html)`)`` ``|>`\
`    ``mapgl``::`[`add_continuous_legend`](https://walker-data.com/mapgl/reference/map_legends.html)`(``legend_title ``=`` ``"Probability"``,`\
`                                 position ``=`` ``"bottom-left"``,`\
`                                 draggable ``=`` ``TRUE``,`\
`                                 values ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``0``, ``0.25``, ``0.50``, ``0.75``, ``1``)``,`\
`                                 colors ``=`` ``viridis``::`[`turbo`](https://sjmgarnier.github.io/viridisLite/reference/viridis.html)`(``n ``=`` ``10``)``)`` ``|>`\
`    ``mapgl``::`[`add_source`](https://walker-data.com/mapgl/reference/add_source.html)`(``"aoi"``, ``aoi``)`` ``|>`\
`    ``mapgl``::`[`add_layer`](https://walker-data.com/mapgl/reference/add_layer.html)`(``id ``=`` ``"aoi_outline"``,`\
`                     source ``=`` ``"aoi"``,`\
`                     type ``=`` ``"line"``,`\
`                     paint ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``"line-color"`` ``=`` ``"blue"``,`\
`                                  ``"line-width"`` ``=`` ``1``,`\
`                                  ``"line-opacity"`` ``=`` ``0.8``)``)`` ``|>`\
`    ``mapgl``::`[`add_source`](https://walker-data.com/mapgl/reference/add_source.html)`(``"cdmx"``, ``cdmx``)`` ``|>`\
`    ``mapgl``::`[`add_layer`](https://walker-data.com/mapgl/reference/add_layer.html)`(``id ``=`` ``"cdmx_outline"``,`\
`                     source ``=`` ``"cdmx"``,`\
`                     type ``=`` ``"line"``,`\
`                     paint ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``"line-color"`` ``=`` ``"white"``,`\
`                                  ``"line-width"`` ``=`` ``0.5``,`\
`                                  ``"line-opacity"`` ``=`` ``0.8``)``)`` ``|>`\
`    ``mapgl``::`[`add_fullscreen_control`](https://walker-data.com/mapgl/reference/add_fullscreen_control.html)`(``position ``=`` ``"top-left"``)`` ``|>`` `\
`    ``mapgl``::`[`add_navigation_control`](https://walker-data.com/mapgl/reference/add_navigation_control.html)`(``)`` ``|>`\
`    ``mapgl``::`[`add_globe_control`](https://walker-data.com/mapgl/reference/add_globe_control.html)`(``)`` ``|>`\
`    ``mapgl``::`[`add_scale_control`](https://walker-data.com/mapgl/reference/add_scale_control.html)`(``)`
