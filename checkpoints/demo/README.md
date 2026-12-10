# Demo checkpoints

The Streamlit app (`app/streamlit_app.py`) loads three files from this folder:

| File | What | Size |
|---|---|---|
| `encoder_fp16.pt` | ResNet-18 encoder weights (float16) | ~22 MB |
| `protector.pt` | protection network weights | ~17 MB |
| `meta.json` | image size, decision threshold, headline metrics | tiny |

They are produced by the last cell of `notebooks/train_colab.ipynb` (`python -m src.export_demo`)
and saved to `MyDrive/revoprint_runs/demo_checkpoints/` and inside `revoprint_results.zip`.
Upload them here (see `DEPLOY.md`). Until then the app shows a "checkpoints not found" message.
