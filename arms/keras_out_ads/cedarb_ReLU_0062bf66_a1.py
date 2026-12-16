import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ReLU/0062bf669adc3ecb1c084c726b19f71019298230.p', 'rb'))

def _scalarize(v):
    if isinstance(v, np.ndarray):
        if v.ndim == 0:
            return v.item()
        if v.size == 1:
            return v.reshape(-1)[0].item()
        return v.tolist()
    return v

data = {k: _scalarize(v) for k, v in data.items()}

tensorflow.keras.layers.ReLU(**data)