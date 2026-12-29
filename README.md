# Visual Defect Detection for Metal Parts

A denoising convolutional autoencoder learns what good parts look like. Parts it
reconstructs poorly are flagged as defective.

## Run
1. Download the `metal_nut` category of MVTec AD from the official MVTec website
   (non-commercial licence, CC BY-NC-SA 4.0) and unpack it to `data/metal_nut`.
2. `pip install -r requirements.txt`
3. `python train.py` (a GPU, e.g. Google Colab, is recommended)
4. `streamlit run app.py`

Optional report button: set `ANTHROPIC_API_KEY` (paid API).

## Limitations
Public benchmark data, not a real production line. Small validation set, so the
threshold is rough. Lighting or position changes can cause false alarms.
