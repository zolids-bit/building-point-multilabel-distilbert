# SkySpark point-tag export

The inference CSV contains final labels as comma-separated text. SkySpark needs
marker tags on the **existing point records** to filter with queries such as
`readAll(point and power)`. The raw point export already has each record's
unique `id`; the original inference notebook discarded it. The notebook now
keeps `id` in future `FINAL_RESULT_INFERENCE.csv` files.

## Try the public synthetic example

From the repository root, run:

```powershell
python "Inferencing on the model/scripts/skyspark_export.py" --source examples/source_points.csv --results examples/predictions.csv --schema examples/tag_schema.csv --out "Inferencing on the model/exports/demo"
```

This prepares two example point updates without a SkySpark connection. The
generated `exports/demo/` folder is ignored by Git.

## Prepare a local site export

Run from the parent `Inferencing on the model` directory:

```powershell
python scripts/skyspark_export.py
```

The tool uses `data/input/`, `data/output/`, and the 74-label training schema
from the sibling training folder. It writes `exports/skyspark/`:

- `plan.csv`: point ID, checked identity fields, final labels and archetypes.
- `point_tag_matrix.csv`: one column per label; `M` means a marker tag to add.
  It is for review or another importer; CSV alone does not update SkySpark.
- `skipped.csv`: points excluded because the source has no `haystackCur` or the
  model returned no tags.
- `apply_001.axon`, etc.: chunks to run in the target SkySpark project's Code
  app. Each chunk checks all its point IDs, point markers, paths, names and
  available equipment references **before** writing that chunk.

For the private HSBC MiQ data reviewed during this project, 1,617 of 1,650
points were ready. Nine had no final labels and 24 had no source
`haystackCur`. These site files are excluded from the public repository.
Rows from the
older CSV, which has no `id`, are matched by the combination of `haystackCur`,
`equipRef`, and `navName`. Matching is independent of row order and fails if
an identity is missing or duplicated. New inference results match by `id` and
cross-check the same fields.

## Apply later in SkySpark

Use a current export from the **same SkySpark project**. Record IDs from a
recreated project will differ. Review `plan.csv` and `skipped.csv`, then open
each numbered `.axon` file in the project's Code app and run it in order.
Regenerate smaller chunks with `--chunk-size 10` if the Code app has trouble
with a large expression. A user with Folio write permission is required.

Each script reads existing records by their exact SkySpark ID. It adds missing
Haystack label markers, an `mlTagged` marker, and `mlArch{Name}` markers for
matched archetypes. It also stores the archetype names in the custom string
tag `mlArchetypes`. Existing point records and their other tags are preserved.
Running a chunk again is safe for unchanged results. Because the workflow is
additive, older predicted tags are not removed if later model output changes.

After applying, examples of direct SkySpark queries are:

```axon
readAll(point and power)
readAll(point and mlTagged)
readAll(point and mlArchElecPower)
```

These `.axon` files have been generated and locally checked, but not run
against SkySpark because no project or license is available here. SkySpark
documents `readById`, `diff`, and `commit` for updating Folio records:

- https://finproducts.atlassian.net/wiki/spaces/JIDD3/pages/34268972122/hx
- https://finproducts.atlassian.net/wiki/spaces/JIDD3/pages/34268971932/docSkySpark
