import os

import pandas as pd

from utils.utils import init_data, name_of

NGUYEN_STD_NAMES = [
    "Nguyen-1", "Nguyen-2", "Nguyen-3", "Nguyen-4",
    "Nguyen-5", "Nguyen-6", "Nguyen-7", "Nguyen-8",
    "Nguyen-9", "Nguyen-10", "Nguyen-11", "Nguyen-12",
]

NGUYEN_CONST_NAMES = [
    "Nguyen-1c", "Nguyen-5c", "Nguyen-7c", "Nguyen-8c", "Nguyen-10c",
]

LIVERMORE_NAMES = [
    "Livermore-1",  "Livermore-2",  "Livermore-3",  "Livermore-4",
    "Livermore-5",  "Livermore-6",  "Livermore-7",  "Livermore-8",
    "Livermore-9",  "Livermore-10", "Livermore-11", "Livermore-12",
    "Livermore-13", "Livermore-14", "Livermore-15", "Livermore-16",
    "Livermore-17", "Livermore-18", "Livermore-19", "Livermore-20",
    "Livermore-21", "Livermore-22",
]

R_NAMES = [
    "R-1", "R-2", "R-3",
    "Rstar-1", "Rstar-2", "Rstar-3",
]

AIFEYNMAN_NAMES = [
    "AIFeynman-1",  "AIFeynman-2", "AIFeynman-3",  "AIFeynman-4", "AIFeynman-5",  "AIFeynman-6",
    "AIFeynman-7", "AIFeynman-8", "AIFeynman-9",  "AIFeynman-10", "AIFeynman-11", "AIFeynman-12",
]

DATASET_NAMES = {
    "nguyen_std":   NGUYEN_STD_NAMES,
    "nguyen_const": NGUYEN_CONST_NAMES,
    "livermore":    LIVERMORE_NAMES,
    "r_series":     R_NAMES,
    "aifeynman":    AIFEYNMAN_NAMES
}

def load_dataset(args):
    # train set
    train_csv = pd.read_csv(os.path.join(args.data_dir, ("%s_train.csv" % args.dataset_id)), header=None)
    train_arr = train_csv.values
    train_X = train_arr[:, :-1]
    train_y = train_arr[:, -1]

    # test set
    test_csv = pd.read_csv(os.path.join(args.data_dir, ("%s_test.csv" % args.dataset_id)), header=None)
    test_arr = test_csv.values
    test_X = test_arr[:, :-1]
    test_y = test_arr[:, -1]

    variables = ["x%d" % i for i in range(train_X.shape[1])]
    args.variables = [name_of(v) for v in variables]

    train_X, train_y = init_data(args, train_X, train_y, args.variables)
    test_X, test_y = init_data(args, test_X, test_y, args.variables)

    return train_X, train_y, test_X, test_y


