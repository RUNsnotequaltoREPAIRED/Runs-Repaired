import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/c57f1eac3e4ea4c65696d5ce1085b20cd355c147.p', 'rb'))

def _sanitize_reg(value):
    if value is None:
        return None
    value = float(value)
    if value != value:  # NaN
        return 0.0
    if value < 0.0:
        value = abs(value)
    if value == float('inf'):
        value = np.finfo(np.float32).max
    return value

for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        data[key] = _sanitize_reg(data[key])

tensorflow.keras.layers.ActivityRegularization(**data)