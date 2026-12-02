# Risk Map of Dengue Transmission in the Metropolitan Area of Mexico City

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`dengueriskcdmx`](https://github.com/fdzul/dengueriskcdmx)`)`\
`#> Loading required package: sf`\
`#> Warning: package 'sf' was built under R version 4.6.1`\
`#> Linking to GEOS 3.13.0, GDAL 3.8.5, PROJ 9.5.1; sf_use_s2() is TRUE`

## Step 1. load the pkgs

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`sf`](https://r-spatial.github.io/sf/)`)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`mapgl`](https://walker-data.com/mapgl/)`)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`terra`](https://rspatial.org/)`)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`tidyterra`](https://dieghernan.github.io/tidyterra/)`)`

## Step 2. load the risk layer

\
`risk`` ``<-`` ``dengueriskcdmx``::`[`ae_raster`](https://fdzul.github.io/dengueriskcdmx/reference/ae_raster.md)`(``layer ``=`` ``"risk"``)`` ``|>`\
`    ``dplyr``::`[`select`](https://dplyr.tidyverse.org/reference/select.html)`(``risk``)`

## Step 3. load the area of interest layers

\
`aoi``  ``<-`` ``dengueriskcdmx``::`[`aoi`](https://fdzul.github.io/dengueriskcdmx/reference/aoi.md)\
`cdmx`` ``<-`` ``rgeomex``::`[`AGEM_inegi19_mx`](https://fdzul.github.io/rgeomex/reference/AGEM_inegi19_mx.html)` ``|>`\
`    ``dplyr``::`[`filter`](https://dplyr.tidyverse.org/reference/filter.html)`(``CVE_ENT`` ``==`` ``"09"``)`` ``|>`\
`    ``dplyr``::`[`select`](https://dplyr.tidyverse.org/reference/select.html)`(``-``NOMGEO``)`

## Step 4. create the risk table

\
`# tabla de riesgo: área y población (Censo 2020, ITER)`\
`tab`` ``<-`` `[`data.frame`](https://rdrr.io/r/base/data.frame.html)`(`\
`    nivel    ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"Very High"``, ``"High"``, ``"Mid"``, ``"Low"``, ``"Very Low"``)``,`\
`    color    ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"#BD0026"``, ``"#FEB24C"``, ``"#FED976"``, ``"#6BAE6B"``, ``"#2C7A3E"``)``,`\
`    km2      ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``170.5``, ``676.9``, ``210.1``, ``161.6``, ``873.8``)``,`\
`    pct_area ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``8.1``, ``32.3``, ``10.0``, ``7.7``, ``41.8``)``,`\
`    hab_M    ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``2.69``, ``9.66``, ``2.06``, ``1.26``, ``4.09``)``,`\
`    pct_pob  ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``13.6``, ``48.9``, ``10.4``, ``6.4``, ``20.7``)``)`\
\
`filas`` ``<-`` `[`paste0`](https://rdrr.io/r/base/paste.html)`(`\
`    ``"<tr><td style='padding:2px 6px;'><span style='display:inline-block;width:10px;height:10px;background:"``,`\
`    ``tab``$``color``, ``";margin-right:5px;'></span>"``, ``tab``$``nivel``, ``"</td>"``,`\
`    ``"<td style='text-align:right;padding:2px 6px;'>"``, `[`formatC`](https://rdrr.io/r/base/formatc.html)`(``tab``$``km2``, format ``=`` ``"f"``, digits ``=`` ``1``, big.mark ``=`` ``","``)``, ``"</td>"``,`\
`    ``"<td style='text-align:right;padding:2px 6px;'>"``, ``tab``$``pct_area``, ``"</td>"``,`\
`    ``"<td style='text-align:right;padding:2px 6px;'>"``, `[`formatC`](https://rdrr.io/r/base/formatc.html)`(``tab``$``hab_M``, format ``=`` ``"f"``, digits ``=`` ``2``)``, ``"</td>"``,`\
`    ``"<td style='text-align:right;padding:2px 6px;'>"``, ``tab``$``pct_pob``, ``"</td></tr>"``, collapse ``=`` ``""``)`\
\
`tabla_html`` ``<-`` `[`paste0`](https://rdrr.io/r/base/paste.html)`(`\
`    ``"<details open style='background:rgba(255,255,255,0.92);padding:5px 7px;border-radius:6px;"``,`\
`    ``"font-family:sans-serif;font-size:10px;box-shadow:0 1px 4px rgba(0,0,0,.3);'>"``,`\
`    ``"<summary style='cursor:pointer;font-weight:bold;'>Risk: area and population</summary>"``,`\
`    ``"<table style='border-collapse:collapse;margin-top:4px;'>"``,`\
`    ``"<tr style='border-bottom:1px solid #999;'><th style='padding:1px 4px;text-align:left;'>Level</th>"``,`\
`    ``"<th style='padding:1px 4px;'>km&sup2;</th><th style='padding:1px 4px;'>% area</th>"``,`\
`    ``"<th style='padding:1px 4px;'>Pop. (M)</th><th style='padding:1px 4px;'>% pop.</th></tr>"``,`\
`    ``filas``,`\
`    ``"<tr style='border-top:1px solid #999;'><td style='padding:1px 4px;'><b>Total</b></td>"``,`\
`    ``"<td style='text-align:right;padding:1px 4px;'>2,092.9</td><td style='text-align:right;padding:1px 4px;'>100</td>"``,`\
`    ``"<td style='text-align:right;padding:1px 4px;'>19.76</td><td style='text-align:right;padding:1px 4px;'>100</td></tr>"``,`\
`    ``"</table><div style='font-size:8px;color:#555;margin-top:3px;'>Population: 2020 Census (INEGI, ITER)</div></details>"``)`

## Step 5. risk map

\
`# define the color and levels`\
`colores_hex`` ``<-`` `[`c`](https://rdrr.io/r/base/c.html)`(``"#BD0026"``, ``"#FEB24C"``, ``"#FED976"``, ``"#6BAE6B"``, ``"#2C7A3E"``)`\
`niveles``     ``<-`` `[`c`](https://rdrr.io/r/base/c.html)`(``"Very High"``, ``"High"``, ``"Mid"``, ``"Low"``, ``"Very Low"``)`\
[`levels`](https://rspatial.github.io/terra/reference/factors.html)`(``risk``)`` ``<-`` ``NULL`\
`risk`` ``<-`` ``terra``::`[`mask`](https://rspatial.github.io/terra/reference/mask.html)`(``risk``, mask ``=`` ``aoi``)`\
\
`# map`\
`mapgl``::`[`maplibre_view`](https://walker-data.com/mapgl/reference/maplibre_view.html)`(``risk``,`\
`                     palette ``=`` ``grDevices``::`[`colorRampPalette`](https://rdrr.io/r/grDevices/colorRamp.html)`(``colores_hex``)``)`` ``|>`\
`    ``mapgl``::`[`add_categorical_legend`](https://walker-data.com/mapgl/reference/map_legends.html)`(``legend_title ``=`` ``"Risk"``,`\
`                                  values ``=`` ``niveles``,`\
`                                  colors ``=`` ``colores_hex``,`\
`                                  position ``=`` ``"bottom-left"``,`\
`                                  draggable ``=`` ``TRUE``)`` ``|>`\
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
`    ``mapgl``::`[`add_fullscreen_control`](https://walker-data.com/mapgl/reference/add_fullscreen_control.html)`(``position ``=`` ``"top-left"``)`` ``|>`\
`    ``mapgl``::`[`add_navigation_control`](https://walker-data.com/mapgl/reference/add_navigation_control.html)`(``)`` ``|>`\
`    ``mapgl``::`[`add_globe_control`](https://walker-data.com/mapgl/reference/add_globe_control.html)`(``)`` ``|>`\
`    ``mapgl``::`[`add_scale_control`](https://walker-data.com/mapgl/reference/add_scale_control.html)`(``)`` ``|>`\
`    ``mapgl``::`[`add_control`](https://walker-data.com/mapgl/reference/add_control.html)`(``html ``=`` ``tabla_html``, position ``=`` ``"top-right"``)`
