```python
import pickle
import numpy as np
import tensorflow


def _scalar(value, default):
    if isinstance(value, np.ndarray):
        flat = value.ravel()
        return flat.flat[0] if flat.size > 0 else default
    if isinstance(value, (list, tuple)):
        return value[0] if len(value) > 0 else default
    return value


data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/7fb5985f23