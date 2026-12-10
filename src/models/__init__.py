"""
Every model, behind one interface (models/base.py): fit(train, val), predict(data), save, load.

    key          class                                   input        features
    lr           logistic_regression.LogisticRegressionModel  title   word TF-IDF (or tfidf_char / emb)
    nb           naive_bayes.NaiveBayesModel             title        word TF-IDF (or tfidf_char)
    dt           decision_tree.DecisionTreeModel         title        word TF-IDF (or tfidf_char / emb)
    rf           random_forest.RandomForestModel         title        word TF-IDF (or tfidf_char / emb)
    linear_svm   svm.LinearSVMModel                      title        character TF-IDF (final_models)
    rbf_svm      svm.RbfSVMModel                         title        char TF-IDF -> SVD + style (final_models)
    xgboost      gradient_boosting.XGBoostModel          title        word + char TF-IDF -> SVD + style (final_models)
    lstm         lstm.LSTMModel                          title        learned or GloVe word embeddings
    transformer  transformer.TransformerModel            title        RoBERTa's own subword embeddings
    vit          vit.ViTModel                            thumbnail    ViT-B/16 image patches

Classes are imported only when asked for (model_class), so training a
scikit-learn model doesn't load PyTorch.
"""

import importlib

REGISTRY = {
    "lr": ("models.logistic_regression", "LogisticRegressionModel", "logistic regression on title features"),
    "nb": ("models.naive_bayes", "NaiveBayesModel", "naive Bayes on title TF-IDF"),
    "dt": ("models.decision_tree", "DecisionTreeModel", "a decision tree on title features"),
    "rf": ("models.random_forest", "RandomForestModel", "a random forest on title features"),
    "linear_svm": ("models.svm", "LinearSVMModel", "linear SVM on character TF-IDF (final_models)"),
    "rbf_svm": ("models.svm", "RbfSVMModel", "RBF SVM on SVD + style features (final_models)"),
    "xgboost": ("models.gradient_boosting", "XGBoostModel", "XGBoost on SVD + style features (final_models)"),
    "lstm": ("models.lstm", "LSTMModel", "bidirectional LSTM on title tokens"),
    "transformer": ("models.transformer", "TransformerModel", "fine-tuned RoBERTa on titles"),
    "vit": ("models.vit", "ViTModel", "partly fine-tuned ViT-B/16 on thumbnails"),
}


def model_class(key):
    """The class registered under a key, e.g. model_class("lr")."""
    if key not in REGISTRY:
        raise KeyError(f"unknown model {key!r}; choose from {', '.join(REGISTRY)}")
    module, cls, _ = REGISTRY[key]
    return getattr(importlib.import_module(module), cls)


def class_from_path(path):
    """A class from "module:Class", as saved in run.json."""
    module, cls = path.split(":")
    return getattr(importlib.import_module(module), cls)
