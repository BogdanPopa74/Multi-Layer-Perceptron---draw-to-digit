import gzip

import numpy as np


def citeste_imagini(cale):
    with gzip.open(cale, "rb") as f:
        octeti = f.read()
    pixeli = np.frombuffer(octeti, dtype=np.uint8, offset=16)
    return pixeli.reshape(-1, 784) / 255.0


def citeste_etichete(cale):
    with gzip.open(cale, "rb") as f:
        octeti = f.read()
    etichete = np.frombuffer(octeti, dtype=np.uint8, offset=8)
    return etichete


def load_data():
    train_images = citeste_imagini("data/train-images-idx3-ubyte.gz")
    train_labels = citeste_etichete("data/train-labels-idx1-ubyte.gz")
    test_images = citeste_imagini("data/t10k-images-idx3-ubyte.gz")
    test_labels = citeste_etichete("data/t10k-labels-idx1-ubyte.gz")
    return train_images, train_labels, test_images, test_labels
