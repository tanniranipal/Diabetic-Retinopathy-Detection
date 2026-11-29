# Diabetic Retinopathy Detection from Colour Fundus Photos

Code for binary diabetic retinopathy (DR) detection (DR present vs. no DR) on ODIR-5K colour fundus
photographs. Five ImageNet-pretrained architectures are trained and evaluated with one shared protocol:
ResNet50 and EfficientNet-B0, plus DenseNet121, VGG16-BN and ViT-B/16.
Metrics: overall ROC-AUC, sensitivity, specificity, female ROC-AUC and male ROC-AUC, with 95 % patient-level
bootstrap confidence intervals.

## Repository layout
```
configs/          one YAML per model (identical hyperparameters)
src/dr_project/   make_manifest, make_splits, crosscheck_odir, datasets, models, metrics,
                  train, aggregate, plot_results, architecture_figure, utils
slurm/            Slurm job scripts (cluster-neutral; pass account/partition at submission)
tests/            pytest suite (splits, metrics, datasets, models, synthetic end-to-end run)
environment.yml   pinned conda environment
```

## 1. Environment
```bash
conda env create -f environment.yml
conda activate dr-detection
export PYTHONPATH=$PWD/src
python -m pytest -q tests          # no data or GPU needed
```

## 2. Data
The ODIR-5K dataset is not included. The code expects the course package in which each eye is one `.npz` file:
```
data/raw/ODIR_Data/{train,val,test}/<patientID>_<left|right>.npz
    slo_fundus : 200x200x3 uint8 image      dr_class : 0/1 (DR label)      male : 0/1
```
Set `DATA_ROOT` if the data lives elsewhere. ODIR-5K: <https://odir2019.grand-challenge.org/dataset/>.

## 3. Reproduce (local)
```bash
# data audit + patient-grouped train/val split (official val is discarded: it duplicates test images)
python -m dr_project.make_manifest --data-root data/raw/ODIR_Data
python -m dr_project.make_splits --seed 42

# train + evaluate one model/seed (threshold chosen on validation, single locked test evaluation)
python -m dr_project.train --config configs/resnet50.yaml --seed 42 \
    --data-root data/raw/ODIR_Data --splits data/splits.csv --out-root results/runs

# repeat for configs/{resnet50,efficientnet_b0,densenet121,vgg16_bn,vit_b_16}.yaml x seeds {42,123,2026}, then:
python -m dr_project.aggregate --runs results/runs --out results
python -m dr_project.plot_results --runs results/runs --out results/figures
```

## 4. Reproduce (Slurm cluster)
Run from the repository root; replace `<account>` and the partitions with your cluster's values.
```bash
mkdir -p logs
sbatch -A <account> -p <cpu-partition> slurm/prep_and_test.sbatch            # tests, audit, splits
sbatch -A <account> -p <gpu-partition> slurm/smoke.sbatch                    # short GPU check
sbatch -A <account> -p <gpu-partition> slurm/train_array.sbatch              # ResNet50 + EfficientNet-B0, 3 seeds
MODELS="densenet121 vgg16_bn vit_b_16" \
  sbatch -A <account> -p <gpu-partition> --array=0-8 slurm/train_array.sbatch  # other families, 3 seeds
sbatch -A <account> -p <cpu-partition> slurm/aggregate.sbatch                # tables + figures
```
Optional environment variables: `CONDA_ENV`, `DATA_ROOT`, `PROJECT_DIR`, `CACHE_DIR`.

## Protocol
- Splits: official test set kept intact for evaluation; validation = ~15 % of official-train patients
  (StratifiedGroupKFold, groups = patient, strata = label x sex, seed 42).
- Input 224x224, ImageNet normalisation; train-only flip, ±15° rotation, brightness/contrast jitter.
- BCE with train-only positive-class weight; AdamW (lr 1e-4, weight decay 1e-4), batch 32, mixed precision,
  ≤30 epochs, early stopping (patience 5) on validation AUC.
- Decision threshold = Youden's J on validation, then applied unchanged to the test set.

Outputs per run (`results/runs/<run_id>/`): `metadata.json`, `history.csv`, `metrics.json`, `preds_{val,test}.csv`, `best.pt`.
