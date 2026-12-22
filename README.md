# Multi-Label Building Point Tagging with DistilBERT

This PyTorch pipeline predicts building management system (BMS) point tags for
use in SkySpark. Point names often encode what a point measures or controls,
but their tags are incomplete or inconsistent. This project explores
predicting multiple Haystack-style tags from a point name so points can
eventually be found and grouped by tag in SkySpark.

## Workflow

```mermaid
flowchart LR
    A[Point path] --> B[Fine-tuned DistilBERT]
    B --> C[Predicted tags]
    C --> D[Path rules add tags]
    D --> E[Final tags]
    E --> F[Match archetype definitions]
    F --> G[Tagged CSV]
    G -.->|Planned write-back| H[SkySpark point records]
```

The rules **add** matching tags; they do not remove model predictions. The
SkySpark write-back is prepared as an ID-matched export, but has not been run
against a live project.

For example, the **synthetic** point `BAS.METER1.ACTIVE_POWER` is represented
in [the sample predictions](examples/predictions.csv) with the tags `ac`,
`active`, `elec`, `power`, `sensor`, and `total`, plus the `elecPower` archetype.
This example illustrates the output format; it is not a measured model result.

## Explore the project

- [Research case study](RESEARCH_SUMMARY.md): timeline, experiments,
  recorded results, model choice, and evaluation limits.
- [Training](<Training the model/README.md>): data preparation, the corrected
  split, and the retraining notebook.
- [Inference and SkySpark export](<Inferencing on the model/README.md>):
  prediction pipeline and an ID-matched tag export.

The public example of the SkySpark export builder runs without the model or
private building data:

```powershell
python "Inferencing on the model/scripts/skyspark_export.py" --source examples/source_points.csv --results examples/predictions.csv --schema examples/tag_schema.csv --out "Inferencing on the model/exports/demo"
python -m unittest discover -s "Inferencing on the model/scripts" -p test_skyspark_export.py
```

## What is and is not validated

The historical model predicts 74 tags and produced a tagged CSV. The original
35k training and Citi Tower test files shared point names, so their saved test
metrics are **not** a clean unseen-site benchmark. I prepared a corrected,
site-disjoint split and retraining notebook, but have not trained a replacement
model or tested the write-back on SkySpark. Details are in the
[research case study](RESEARCH_SUMMARY.md).

Site exports, full point paths, model weights, and generated Axon files remain
local and are excluded from Git. The public repo contains code, documentation,
aggregate results, and synthetic examples. The two local model files are each
about 271 MB and exceed GitHub's ordinary file limit.
