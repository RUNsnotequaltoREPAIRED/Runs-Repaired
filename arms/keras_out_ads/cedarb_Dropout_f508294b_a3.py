import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/f508294bb8d5f662924bd9080759ffacf222c298.p', 'rb'))

def _scalar(v):
    if isinstance(v, np.ndarray):
        if v.ndim == 0:
            return v.item()
        if v.size == 1:
            return v.reshape(-1)[0].item()
        return v.tolist()
    return v

data = {k: _scalar(v) for k, v in data.items()}
tensorflow.keras.layers.Dropout(**data)