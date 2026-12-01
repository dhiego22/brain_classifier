import collections
import pandas as pd

def build_labels(csv_file):

    fold = pd.read_csv(csv_file)

    labels = (
        fold.set_index("ID")["Class"]
        .to_dict()
    )

    labels = collections.OrderedDict(
        sorted(labels.items())
    )

    labels = {
        f"{k}.nii.gz": v
        for k, v in labels.items()
    }

    mapping = {
        "HC": 0,
        "PPTH": 1,
        "APTH": 2,
        "MIG": 3,
    }

    for k, v in labels.items():
        labels[k] = mapping[v]

    return labels
