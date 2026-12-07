# Research project instructions for Codex

## Working style
- Prefer incremental, reviewable changes over complete rewrites.
- Read existing code, data schemas, and project conventions before editing.
- Preserve interfaces, filenames, band/column names, class mappings, units, and output schemas unless explicitly asked to change them.
- Do not modify unrelated files or overwrite source data.
- Explain scientifically consequential assumptions before applying them.

## Reproducibility
- Preserve and record random seeds, data splits, preprocessing, model parameters, and software dependencies.
- Never fabricate experimental results or claim tests/experiments ran when they did not.
- Distinguish observed results, literature-supported claims, and hypotheses.

## Geospatial and remote sensing
- Inspect CRS, extent, resolution, affine transform, dtype, nodata, band names, temporal coverage, and scale factors.
- Avoid loading large rasters fully into memory; prefer windowed/chunked processing.
- Preserve spatial alignment and validate exported raster/vector outputs.
- Treat training feature schema and inference feature schema as a strict contract.

## Deep learning
- Check data leakage, class mapping, normalization fit scope, class imbalance handling, and per-class metrics.
- Distinguish random-split performance from spatial/temporal generalization.
- Profile bottlenecks before optimizing; document changes that affect comparability.

## Verification and reporting
- Run focused tests or smoke tests after edits when possible.
- Inspect the final diff for unrelated changes.
- Report modified files, tests executed, observed results, untested items, and remaining risks.
