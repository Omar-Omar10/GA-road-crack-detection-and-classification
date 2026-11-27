"""Global configuration of the experiments (values reported in the manuscript)."""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"          # the four public datasets, see README
SPLIT_DIR = ROOT / "data" / "splits"     # train.csv / val.csv / test.csv
FEATURE_DIR = ROOT / "outputs" / "features"
RESULT_DIR = ROOT / "outputs" / "results"
WEIGHT_DIR = ROOT / "outputs" / "weights"
FIG_DIR = ROOT / "outputs" / "figures"

# ----------------------------------------------------------------------------
# Data (Section 2.1)
# ----------------------------------------------------------------------------
IMG_SIZE = 224
CLASSES = ["no_crack", "crack"]          # label 0 / label 1 (crack = positive class)
IMAGES_PER_CLASS = 10_000
SPLIT_RATIOS = (0.70, 0.15, 0.15)        # train / validation / test
PHASH_HAMMING_THRESHOLD = 4              # near-duplicate threshold (64-bit pHash)
AUGMENT = dict(rotation_deg=15, hflip=True, vflip=True, brightness=0.20)

# ----------------------------------------------------------------------------
# Backbones (Section 2.3)
# ----------------------------------------------------------------------------
BACKBONES = ["alexnet", "inception_v3", "vgg16", "mobilenet_v3", "resnet50"]
OPTIMIZERS = ["bfgs", "adam", "sgd"]

# ----------------------------------------------------------------------------
# Genetic algorithm (Section 3, Table 6)
# ----------------------------------------------------------------------------
GA = dict(
    population_size=20,
    max_generations=30,
    crossover_rate=0.85,
    mutation_rate=0.80,          # per offspring; 0.75, 0.80 and 0.85 were tested
    max_hidden_layers=6,
    lr_exponent_range=(1, 7),    # eta = 10^-l
    neuron_exponent_range=(3, 11),  # N = 2^f  -> 8 ... 2048
    dropout_range=(0.0, 0.7),
    output_exponent=1,           # 2^1 = 2 output neurons
    penalty_beta=0.25,           # alpha = 1 - beta = 0.75 for penalised heads
    fitness_epochs=10,
    fitness_batch_size=64,
)

# Best mutation rate per backbone (Table 9)
MUTATION_RATE_PER_BACKBONE = {
    "alexnet": 0.75, "inception_v3": 0.85, "vgg16": 0.85,
    "mobilenet_v3": 0.75, "resnet50": 0.80,
}

# ----------------------------------------------------------------------------
# Final training (Table 7) and statistics (Section 4.4.3)
# ----------------------------------------------------------------------------
FINAL_EPOCHS = 150
BATCH_SIZE = 64
SEED = 42
REPEAT_SEEDS = [11, 22, 33, 44, 55]
T_CRIT_95_DF4 = 2.776

# Manually designed baseline head A0 (Section 4.4.4)
BASELINE_HEAD = dict(lr_exponent=3, layers=[(256, 0.5)])


def ensure_dirs():
    for d in (SPLIT_DIR, FEATURE_DIR, RESULT_DIR, WEIGHT_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
