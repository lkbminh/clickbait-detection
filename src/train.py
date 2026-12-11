"""
Train one model on one split: every round trained, scored and its predictions
saved. Legacy models keep the best round; frozen fusion models keep all rounds
by default (see utils/experiment.py).

Examples (from the project root):
    .venv/Scripts/python.exe src/train.py lr
    .venv/Scripts/python.exe src/train.py lr --features emb --vectors data/vectors/glove.6B.300d.txt
    .venv/Scripts/python.exe src/train.py lstm --vectors data/vectors/glove.6B.300d.txt
    .venv/Scripts/python.exe src/train.py transformer --scheme random
    .venv/Scripts/python.exe src/train.py vit
    .venv/Scripts/python.exe src/train.py mlp_fusion --cache-dir data/cache/fusion
    .venv/Scripts/python.exe src/train.py cross_attention_fusion --batch-size 4
    .venv/Scripts/python.exe src/train.py tfidf_vit_fusion --cache-dir data/cache/fusion
    .venv/Scripts/python.exe src/train.py lr -h          # the options of one model
    .venv/Scripts/python.exe src/train.py lr --final     # the deployed model: every video, settings
                                                         # from the channel-fold run (models/final/lr_tfidf/)

Outputs, for run name <model> (e.g. lr_tfidf) and split <scheme>:
    results/<file>.csv                              scores of every round
    results/predictions/<model>__<scheme>.csv       test predictions (video_id, fold, final_label, prob)
    results/predictions/val/<model>__<scheme>.csv   validation predictions
    models/<scheme>/<model>/                        the best round's weights + run.json
"""

import argparse

from models import REGISTRY, model_class
from utils.experiment import RUN_OPTIONS, add_run_args, run_experiment, run_final


def main():
    models = "\nmodels:\n" + "\n".join(f"  {key:12s} {desc}" for key, (_, _, desc) in REGISTRY.items())

    # The model's own options depend on which model is asked for, so read that first.
    first = argparse.ArgumentParser(add_help=False)
    first.add_argument("model", nargs="?", choices=list(REGISTRY))
    chosen, _ = first.parse_known_args()

    parser = argparse.ArgumentParser(description=__doc__ + models, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=list(REGISTRY))
    add_run_args(parser)
    if chosen.model:
        model_class(chosen.model).add_args(parser)
    args = parser.parse_args()

    cls = model_class(args.model)
    params = {k: v for k, v in vars(args).items() if k not in (*RUN_OPTIONS, "model")}
    if args.final:
        if args.scheme != "channel" or args.no_save or args.resume_folds:
            parser.error("--final trains on every video and always saves; don't combine it with --scheme, --no-save "
                         "or --resume-folds")
        run_final(lambda: cls(**params), params=params)
        return
    run_experiment(lambda: cls(**params), args.scheme, save=not args.no_save, keep=args.keep, params=params,
                   resume=args.resume_folds)


if __name__ == "__main__":
    main()
