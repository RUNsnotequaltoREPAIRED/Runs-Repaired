import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ReLU/8577da6e4348321975a02be92cccee7c84e6e9e0.p', 'rb'))


def to_scalar(value):
    if isinstance(value, np.ndarray):
        flat = value.ravel()
        if flat.size > 0:
            item = flat[0]
            return item.item() if hasattr(item, 'item') else item
        return 0.0
    return value


data = {key: to_scalar(val) for key, val in data.items()}

tensorflow.keras.layers.ReLU(**data)