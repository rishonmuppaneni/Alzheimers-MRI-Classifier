# Alzheimer's Disease Stage Classification from MRI

A deep learning project that classifies brain MRI slices into four stages of dementia, and measures how much a common testing mistake can inflate the results.

[See this project on my website](https://rishonmuppaneni.github.io/work)

**Paper:** "Leakage-Aware Evaluation of an Imbalance-Robust MobileNetV2 Framework for Dementia Stage Classification from OASIS MRI Slices," accepted at the IEEE ISASF2026 Conference, November 2026.

> **This is a research project, not a medical tool.** It must not be used to diagnose anyone.

## The problem

- **Uneven data:** some dementia stages have far fewer patients than others. Only two people in the dataset have moderate dementia.
- **Data leakage:** each patient has many MRI slices. If slices are split at random, the same brain can appear in both training and testing. The model can then recognize the patient instead of the disease, which makes the scores look better than they are.

## Approach

1. **Split by patient,** so that each person's scans are only in training, validation or testing. The code also runs a random image split to measure the effect of leakage.
2. **Use MobileNetV2,** pretrained on ImageNet, with new classification layers. It is trained in two stages: first the new layers, then the last 30 layers of MobileNetV2.
3. **Handle the uneven data** with class weights, focal loss, and a decision threshold for each stage, set using validation data.
4. **Compare against simpler models:** logistic regression and a small CNN.
5. **Measure uncertainty** with repeated splits, confidence intervals based on resampling patients, and statistical tests.

## Dataset

The project uses 2D slices from the OASIS-1 brain MRI dataset: 86,437 images from 347 people, in four classes.

| Class | Clinical Dementia Rating |
|---|---|
| Non-demented | 0 |
| Very mild dementia | 0.5 |
| Mild dementia | 1 |
| Moderate dementia | 2 |

The images are not included here. I used a version of the dataset shared publicly on Kaggle. The original scans come from the OASIS project:

> Marcus, D. S., et al. (2007). Open Access Series of Imaging Studies (OASIS): Cross-Sectional MRI Data in Young, Middle Aged, Nondemented, and Demented Older Adults. *Journal of Cognitive Neuroscience, 19*(9), 1498–1507.

## Results

Results will be added soon.

## Code

This is a refactored version of my original Google Colab notebook.

| File | Purpose |
|---|---|
| [`oasis_pipeline.py`](code/oasis_pipeline.py) | Data splits, models, training and evaluation |
| [`extract_features.py`](code/extract_features.py) | Saves MobileNetV2 features for every image |
| [`frozen_experiments.py`](code/frozen_experiments.py) | Compares ways of handling the uneven data |
| [`binary_experiments.py`](code/binary_experiments.py) | Simpler test: dementia or no dementia |
| [`make_tables.py`](code/make_tables.py), [`make_figures.py`](code/make_figures.py) | Build the tables and figures from saved results |
| [`run_all.sh`](code/run_all.sh), [`run_reduced.sh`](code/run_reduced.sh) | Run the experiments |

## Running it

The code uses Python 3.13 and TensorFlow, and runs without a GPU. Put the images in four folders named `Non Demented`, `Very mild Dementia`, `Mild Dementia` and `Moderate Dementia`, then:

```bash
pip install -r requirements.txt
cd code
export DATA=/path/to/your/images
mkdir -p ../results/logs

python extract_features.py --data_dir "$DATA" --out ../results/features_mobilenetv2_224.npz
python frozen_experiments.py --features ../results/features_mobilenetv2_224.npz --out_dir ../results/frozen_subject --protocols subject
python binary_experiments.py --features ../results/features_mobilenetv2_224.npz --out_dir ../results/binary
bash run_reduced.sh
python make_tables.py --results ../results --out ../tables
python make_figures.py --results ../results --out ../figures
```

## Credits

Created by Rishon Muppaneni, 2025–2026, with mentorship from Shashank Mishra.
