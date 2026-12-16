```python
import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/9e2c92295028b2b404fd5c2779d723a7a409284f.p', 'rb'))


def coerce_rate(rate):
    if rate is None:
        return 0.5
    if isinstance(rate, np.ndarray):
        flat = rate.reshape(-1)
        rate = flat[0] if flat.size else 0