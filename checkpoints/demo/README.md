# Demo checkpoints

The Streamlit app loads these three files from this folder:

- `encoder_fp16.pt`: encoder weights in fp16 (~22 MB)
- `protector.pt`: protection network weights (~17 MB)
- `meta.json`: image size and decision threshold

They come from the last cell of the Colab notebook (`python -m src.export_demo`).
