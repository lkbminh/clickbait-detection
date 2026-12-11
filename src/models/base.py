"""
The interface every model follows, text or image, classic or neural.

    model = SomeModel(**hyperparameters)   nothing is loaded or trained yet
    model.fit(train, val)                  train / val: DataFrames of dataset.csv rows.
                                           Trains on train only; val is only for choices
                                           (hyperparameters, early stopping, calibration).
    model.fixed = {...}; model.fit(train, None)
                                           the final model (train.py --final): no validation
                                           part, so the choices are fixed beforehand: grid
                                           settings (C, alpha, ...) or "epochs" to train.
    p = model.predict(data)                p(clickbait), one float in [0, 1] per row, in order.
                                           data: a DataFrame of dataset.csv rows, or a list of
                                           inputs (cleaned titles, or thumbnail paths for the ViT).
    model.info                             what fit() chose (C, best epoch, ...), for the results
    model.save(folder)                     write the trained weights into a folder
    SomeModel.load(folder)                 read them back: a model ready to predict()

and, for the command line (src/train.py):

    SomeModel.add_args(parser)             its hyperparameters as options; each option's
                                           name is a keyword of the constructor
    model.name                             the run name: results, predictions and weights use it
    model.results_file                     scores go to results/<results_file>.csv
"""

from utils.data import SEED, TEXT


def fixed_epochs(model):
    """How many epochs the final model (fit(train, None)) trains: model.fixed["epochs"]."""
    if not model.fixed or "epochs" not in model.fixed:
        raise ValueError("fit(train, None) needs model.fixed = {'epochs': n} (see utils.experiment.final_recipe)")
    return int(model.fixed["epochs"])


class BaseModel:
    input_column = TEXT    # the dataset.csv column predict() reads from a DataFrame
    results_file = None    # results/<results_file>.csv
    verbose = False        # True: prints per-epoch progress, so the fold loop prints a "fold k" header

    def __init__(self):
        self.seed = SEED   # the fold loop sets SEED + fold before fit()
        self.info = {}
        self.fixed = None  # fit(train, None): the fixed choices (see the docstring)

    @property
    def name(self):
        raise NotImplementedError

    @staticmethod
    def add_args(parser):
        """Add this model's hyperparameters to an argparse parser."""

    def fit(self, train, val):
        raise NotImplementedError

    def predict(self, data):
        raise NotImplementedError

    def save(self, folder):
        raise NotImplementedError

    @classmethod
    def load(cls, folder):
        raise NotImplementedError

    def inputs(self, data):
        """The model's inputs as a list: its column of a DataFrame, or the list itself."""
        if hasattr(data, "columns"):
            return data[self.input_column].tolist()
        return list(data)
