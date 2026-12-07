# Example prompts

## Review an existing GEE feature script
`$remote-sensing-workflow $scientific-code-review` Review the current feature extraction script. Preserve the 315-feature schema, names, ordering, AOI, and temporal definitions. Identify discrepancies first; make only the requested minimal patch and validate the resulting band count and order.

## Optimize a large raster pipeline
`$geospatial-data-processing $scientific-code-review` Inspect the current Rasterio pipeline for memory and I/O bottlenecks. Do not change CRS, resolution, nodata policy, output values, or file schema. Profile or estimate before proposing optimizations.

## Debug a PyTorch classifier
`$pytorch-research $scientific-code-review` Trace the current dataset, class mapping, loss, and evaluation code. Check whether class weights and focal loss are combined appropriately. Do not change the model until the failure mode is demonstrated.

## Record a model experiment
`$research-experiment-management` Create a reproducible run configuration and reporting structure using the existing project conventions. Do not move raw data or overwrite previous runs.
