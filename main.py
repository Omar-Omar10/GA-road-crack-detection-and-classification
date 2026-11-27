"""Command-line entry point.

Examples
  python main.py prepare                                   # clean, balance and split the data
  python main.py features --backbone resnet50              # cache frozen-backbone features
  python main.py ga       --backbone resnet50 --optimizer adam
  python main.py train    --backbone resnet50 --optimizer adam --timing
  python main.py stats    --backbone resnet50 --optimizer adam   # 5 seeds + paired t-test
  python main.py ablation --backbone resnet50 --optimizer adam
  python main.py all                                       # every backbone x optimizer
  python main.py figures
"""
import argparse

import config as C


def main():
    ap = argparse.ArgumentParser(description="GA-optimised FC heads for road crack detection")
    ap.add_argument("step", choices=["prepare", "features", "ga", "train", "stats", "ablation", "all", "figures"])
    ap.add_argument("--backbone", choices=C.BACKBONES, default="resnet50")
    ap.add_argument("--optimizer", choices=C.OPTIMIZERS, default="adam")
    ap.add_argument("--mutation-rate", type=float, default=None)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--timing", action="store_true", help="measure inference time (batch size 1)")
    a = ap.parse_args()

    if a.step == "prepare":
        from src.prepare_dataset import main as prepare
        prepare()
        return
    if a.step == "figures":
        from make_figures import main as figures
        figures()
        return

    from src import pipeline as P
    if a.step == "features":
        P.extract_features(a.backbone)
    elif a.step == "ga":
        P.ga_search(a.backbone, a.optimizer, a.mutation_rate, a.seed)
    elif a.step == "train":
        P.train_final(a.backbone, a.optimizer, P.load_ga_head(a.backbone, a.optimizer),
                      a.seed, "ga", timing=a.timing)
    elif a.step == "stats":
        P.repeated_runs(a.backbone, a.optimizer)
    elif a.step == "ablation":
        P.ablation(a.backbone, a.optimizer)
    elif a.step == "all":
        for bb in C.BACKBONES:
            P.extract_features(bb)
            for opt in C.OPTIMIZERS:
                P.ga_search(bb, opt)
                P.train_final(bb, opt, P.load_ga_head(bb, opt), C.SEED, "ga", timing=True)


if __name__ == "__main__":
    main()
