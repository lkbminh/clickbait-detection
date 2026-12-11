"""
Every model, behind one interface (models/base.py): fit(train, val), predict(data), save, load.

    key          class                                   input        features
    lr           logistic_regression.LogisticRegressionModel  title   word TF-IDF (or tfidf_char / emb)
    nb           naive_bayes.NaiveBayesModel             title        word TF-IDF (or tfidf_char)
    dt           decision_tree.DecisionTreeModel         title        word TF-IDF (or tfidf_char / emb)
    rf           random_forest.RandomForestModel         title        word TF-IDF (or tfidf_char / emb)
    linear_svm   svm.LinearSVMModel                      title        word + character TF-IDF
    rbf_svm      svm.RbfSVMModel                         title        char TF-IDF -> SVD + style
    xgboost      gradient_boosting.XGBoostModel          title        word + char TF-IDF -> SVD + style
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
    "linear_svm": ("models.svm", "LinearSVMModel", "linear SVM on word + character TF-IDF"),
    "rbf_svm": ("models.svm", "RbfSVMModel", "RBF SVM on SVD + style features"),
    "xgboost": ("models.gradient_boosting", "XGBoostModel", "XGBoost on SVD + style features"),
    "lstm": ("models.lstm", "LSTMModel", "bidirectional LSTM on title tokens"),
    "transformer": ("models.transformer", "TransformerModel", "fine-tuned RoBERTa on titles"),
    "vit": ("models.vit", "ViTModel", "partly fine-tuned ViT-B/16 on thumbnails"),
    "mlp_fusion": ("models.mlp_fusion", "MLPFusionModel", "frozen RoBERTa + ViT CLS vectors with an MLP"),
    "cross_attention_fusion": ("models.cross_attention_fusion", "CrossAttentionFusionModel",
                               "frozen RoBERTa + ViT tokens with bidirectional cross-attention"),
    "tfidf_vit_fusion": ("models.tfidf_vit_fusion", "TfidfViTFusionModel", "train-only TF-IDF + frozen ViT CLS with an MLP"),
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
