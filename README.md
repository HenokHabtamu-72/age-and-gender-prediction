# Age and gender prediction with UTKFace

One convolutional network learns two tasks from the same face crop. A shared feature extractor feeds an age regressor and a classifier for UTKFace’s two gender labels. The project compares a four-block baseline with a deeper network that uses squeeze-and-excitation.

[Model architecture](src/model.py) · [Training history](outputs/logs/baseline_cnn/history.csv) · [Split summary](outputs/results/split_distribution_summary.csv)

## Baseline results

The [included run](outputs/models/baseline_cnn/train_config.json) reached its lowest validation loss at epoch 27. These are validation measurements from that run. The test split is reserved for separate evaluation.

| Training images | Validation images | Test images | Validation age MAE | Validation label accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 16,593 | 3,556 | 3,556 | 5.51 years | 89.31% |

![Training and validation age error over time](outputs/plots/baseline_cnn/training_age_mae.png)

## Try the included model

Run these commands from the repository root. Create an environment with `python -m venv .venv`, then activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux.

```sh
python -m pip install -r requirements.txt
python src/inference.py --checkpoint outputs/models/baseline_cnn/best_model.pt --image path/to/cropped-face.jpg
```

Replace the image path with a face crop you have permission to use. The script resizes the whole image. It prints the age estimate, a binary label and the model’s score for label 1. UTKFace encodes male as 0 and female as 1. These dataset labels cannot establish someone’s gender identity or verify their age.

The included checkpoint also contains an older age-bracket output. The loader skips its four unused parameters and checks the remaining weights strictly.

## Train and evaluate

1. Place the UTKFace images in `data/UTKFace/` using the original `age_gender_race_timestamp.jpg.chip.jpg` filenames. The image dataset is separate from the repository.
2. Rebuild the CSV files on your machine. The preparation script stores absolute image paths and splits the data into training, validation and test sets with seed 42.
3. Train under a new experiment name to keep the bundled checkpoint intact. Training selects the epoch with the lowest total validation loss.

```sh
python src/prepare_data.py --data_dir data/UTKFace
python src/train.py --split_csv outputs/results/utkface_splits.csv --experiment_name local_baseline --variant baseline --epochs 25
python src/evaluate.py --split_csv outputs/results/utkface_splits.csv --checkpoint outputs/models/local_baseline/best_model.pt --split_name test
```

## Compare models

The naive benchmark predicts the training set’s mean age and most frequent label. The ablation script compares the baseline with two runs of the deeper model using different age losses.

```sh
python src/benchmarks_naive.py --split_csv outputs/results/utkface_splits.csv --split_name test
python src/train.py --split_csv outputs/results/utkface_splits.csv --experiment_name local_se --variant improved_with_se --epochs 35 --dropout 0.35 --age_loss huber
python src/run_ablation.py --split_csv outputs/results/utkface_splits.csv --eval_split test
```

Look under `outputs/` for model checkpoints, training logs, plots and per-split predictions. Inspect generated files before sharing them because they may include local paths and sample images.
