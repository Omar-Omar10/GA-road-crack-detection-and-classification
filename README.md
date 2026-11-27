# GA-Optimized Fully Connected Layers for Road Crack Detection

A genetic algorithm (GA) jointly optimises the **learning rate** and the **fully connected (FC) head** (number of hidden layers ≤ 6, neurons 8–2048, dropout 0–0.7) of five frozen ImageNet backbones: AlexNet, Inception-V3, VGG16, MobileNet-V3 and ResNet50. The fitness of a candidate is its validation F1-score multiplied by a penalty factor α that discourages heads whose width increases with depth.

```
image 224×224×3 ─► frozen backbone ─► stored features ─► FC head (decoded from a 14-gene chromosome) ─► softmax (Crack / No crack)
                                                     ▲
                    GA: roulette selection, single-point crossover (0.85), mutation, elitism
                    fitness = α × F1(validation),  α = 1 or 0.75
```

## Repository layout

```
config.py               all hyper-parameters of the paper (Tables 6 and 7, seeds, split ratios)
main.py                 command-line entry point
src/prepare_dataset.py  cleaning (corrupted files, pHash near-duplicates, ambiguous labels), balancing, 70/15/15 split
src/data.py             loading, crop / resize / zero-padding, training augmentation
src/models.py           frozen backbones, FC head (Glorot-uniform init), inference timing
src/ga.py               chromosome encoding, operators, penalty factor, GA loop (Algorithm 1)
src/train_head.py       Adam / SGD / BFGS training of the head, metrics (accuracy, sensitivity, specificity, F1)
src/pipeline.py         feature caching, GA search, final training, 5-seed statistics, ablation
compare_sota.py         ViT-B/16, Swin-T, EfficientNet-B0/B3 baselines (PyTorch + timm)
make_figures.py         training curves, confusion matrix, GA convergence, bar charts
tests/test_ga.py        unit tests of the GA (no GPU needed)
```

## Installation

```bash
git clone https://github.com/<user>/ga-crack-detection.git
cd ga-crack-detection
pip install -r requirements.txt
```

Tested set-up of the paper: Google Colab, NVIDIA Tesla T4 (16 GB), Python 3.10, TensorFlow 2.15, CUDA 12.2, cuDNN 8.9. PyTorch/torchvision is needed only for the AlexNet backbone (no ImageNet AlexNet in `tf.keras.applications`) and for `compare_sota.py`.

## Data

Download the four public datasets and arrange them as `data/raw/<source>/{crack,no_crack}/`:

| Source | Link |
|---|---|
| Asphalt_crack_img_data | https://github.com/kylelee417/Asphalt_Crack_Segmentation |
| EdmCrack600 | https://github.com/mqp2259/EdmCrack600 |
| SDNET2018 | https://digitalcommons.usu.edu/all_datasets/48/ |
| Surface Crack Detection | https://www.kaggle.com/datasets/arunrk7/surface-crack-detection |

Images rejected by the manual label check are listed (one path relative to `data/raw/` per line) in `data/ambiguous_labels.txt`. `python main.py prepare` writes the split to `data/splits/` (`train.csv`, `val.csv`, `test.csv`); these files are committed so that the exact split of the paper can be reused.

## Usage

```bash
python main.py prepare                                    # cleaning + balanced 70/15/15 split
python main.py features --backbone resnet50               # run the frozen backbone once, store features
python main.py ga       --backbone resnet50 --optimizer adam   # GA search (P = 20, G = 30, 10 epochs per evaluation)
python main.py train    --backbone resnet50 --optimizer adam --timing   # 150 epochs, batch 64, test metrics
python main.py stats    --backbone resnet50 --optimizer adam   # 5 seeds (11…55), mean ± SD, 95 % CI, paired t-test vs. baseline
python main.py ablation --backbone resnet50 --optimizer adam   # variants A0–A4
python main.py all                                        # 5 backbones × 3 optimizers
python compare_sota.py --all                              # Table 12 baselines
python main.py figures
python tests/test_ga.py                                   # unit tests
```

Results are written as JSON files to `outputs/results/`, weights to `outputs/weights/` and figures to `outputs/figures/`.

## Implementation notes

* **Validation / test separation.** The validation set is used only for the GA fitness and model selection; the test set is used once, for the final metrics.
* **Stored features.** Because the backbone is frozen, its features are computed once. For the final training, `AUG_VIEWS = 5` augmented copies of each training image (rotation ±15°, flips, brightness ±20 %) are stored and one copy is drawn per image and per epoch. No augmentation is used during the GA search.
* **BFGS.** The head is trained full-batch with SciPy's L-BFGS-B (limited-memory BFGS); the step length comes from the line search, so the GA learning rate is not used by this optimiser.
* **Fitness cache.** Identical heads are evaluated once, so a GA run needs at most P + G·P = 620 trainings.
* **Reproducibility.** Seed 42 for the split, the GA and the main training; seeds 11, 22, 33, 44, 55 for the repeated runs.

