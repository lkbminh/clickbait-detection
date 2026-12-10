"""
Shared code that is not a model: data, text, features, evaluation, results and the fold loop.

    utils.paths       where data, results and weights live
    utils.data        loading data/dataset.csv and its splits (TEXT, IMAGE, LABEL columns)
    utils.text        title cleaning, the tokenizer, word vectors
    utils.features    TF-IDF and averaged-word-vector features for the classic models
    utils.evaluation  the metrics every model is scored with
    utils.results     saving and loading scores and predictions
    utils.experiment  the fold loop that trains, scores and saves any model (run_experiment)

Every model in models/ follows the interface in models/base.py.
"""
