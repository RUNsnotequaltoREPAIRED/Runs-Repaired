import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ReLU/8577da6e4348321975a02be92cccee7c84e6e9e0.p', 'rb'))

def to_scalar(v):
    if isinstance(v, np.ndarray) and v.size == 1:
        return v.item()
    if isinstance(v, (list, tuple)) and len(v) == 1 and isinstance(v[0], (int, float, np.number)):
        return v[0]
    return v

data = {k: to_scalar(v) for k, v in data.items()}

tensorflow.keras.layers.ReLU(**data)