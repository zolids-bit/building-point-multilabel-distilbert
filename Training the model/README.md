# Training

The historical training notebook remains local because it had incomplete
validation code and output cells containing real point names. The recorded
aggregate metrics and their limits are in [the research case study](../RESEARCH_SUMMARY.md).

The packaged historical training and Citi Tower test data overlap. For a new
evaluation, [the corrected notebook](Training_ML_Model_site_disjoint.ipynb)
uses a 30,004-row training set and an 8,578-row Citi Tower test set with no
matching point names. The [preparation script](prepare_site_disjoint_data.py)
rebuilds these local CSVs from the private source exports. The corrected
notebook has not been executed, so it has no new model weights or metrics.

The site CSV/XLSX files, historical notebook, and model weights are kept locally
and excluded from Git. To run training, supply the private data in the paths named in the
notebook, mount Google Drive in Colab, and follow the notebook cells. The
current notebook uses `torch`, `transformers`, `scikit-learn`, `numpy`,
`pandas`, and `tqdm`.
