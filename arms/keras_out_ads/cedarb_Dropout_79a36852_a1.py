import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/79a3685230b751a9df7b769569c685fc70c415de.p', 'rb'))


def _to_scalar(v):
    if isinstance(v, np.ndarray):
        if v.size == 0:
            return 0.0
        return v.ravel()[0].item()
    if isinstance(v, np.generic):
        return v.item()
    return v


data = {k: _to_scalar(v) for k, v in data.items()}
tensorflow.keras.layers.Dropout(**data)