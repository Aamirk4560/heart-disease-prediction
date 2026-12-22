# Changelog

## First GitHub version

Changes from the original [Hugging Face Space](https://huggingface.co/spaces/aamirk4560/Heart-disease-Prediction-model):

- Fixed wrong predictions: the app passed the raw ST depression value where the model expected 0 or 1.
- The model now uses the actual measurements instead of broad categories. In the earlier data, an ST depression of 0 had been replaced with the average, 1.48.
- The model is trained once instead of on every click.
- Added cross-validated scores and tests.
