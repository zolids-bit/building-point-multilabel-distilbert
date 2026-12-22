# Inference and SkySpark export

This folder contains the historical 74-tag inference workflow and a prepared
route for writing its labels to existing SkySpark point records.

## Layout

| Path | Purpose |
| --- | --- |
| `Inference (Model + IF Statements + Archtype).ipynb` | Main model → additive rules → archetype notebook |
| `model/` | Local DistilBERT model and tokenizer vocabulary (excluded from Git) |
| `data/input/` | Local SkySpark point export (excluded from Git) |
| `data/reference/` | Local archetype definitions and label-order CSV (excluded from Git) |
| `data/output/` | Local final predictions (excluded from Git) |
| `scripts/` | SkySpark export builder and its tests |
| `exports/skyspark/` | Generated, ID-matched update plan and Axon chunks (excluded from Git) |
| `docs/` | Detailed SkySpark export instructions |

## Run inference

The full notebook needs the local model weights and private site data, which
are not included in the public repository. Open JupyterLab **from this folder**
so notebook-relative paths resolve.
The notebook uses Python with `numpy`, `pandas`, `tqdm`, `torch`, and
`transformers`. Run its cells in order. It reads the point export in
`data/input/`, loads weights from `model/`, uses the archetype list in
`data/reference/`, and writes `data/output/FINAL_RESULT_INFERENCE.csv`.
For another site, replace the input CSV and update the notebook's
`inference_directory`. The input must contain `id`, `haystackCur`, `equipRef`,
and `navName`. The notebook now retains `id` in newly generated results.

The included model and output are historical. A corrected site-disjoint
training split exists in the sibling `Training the model` folder, but the model
has not been retrained on it. See the repository's `RESEARCH_SUMMARY.md` for
the evaluation limits.

## Prepare SkySpark updates

For a synthetic example that works in the public repository, run from the
repository root:

```powershell
python "Inferencing on the model/scripts/skyspark_export.py" --source examples/source_points.csv --results examples/predictions.csv --schema examples/tag_schema.csv --out "Inferencing on the model/exports/demo"
python -m unittest discover -s "Inferencing on the model/scripts" -p test_skyspark_export.py
```

The first command creates `exports/demo/`. It does not connect to SkySpark.
With the private local files present, `python scripts/skyspark_export.py`
refreshes `exports/skyspark/`. Read [the export guide](docs/README_SkySpark_Export.md) before using
the generated Axon scripts in a SkySpark project.

The local `api/` prototype is excluded from the portfolio repository because
it was not part of the validated inference workflow.
