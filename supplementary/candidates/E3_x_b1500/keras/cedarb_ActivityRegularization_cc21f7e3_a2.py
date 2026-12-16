import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/cc21f7e3bc5d4f6222fbf374db95cfec633529b5.p', 'rb'))

# Sanitize regularizer strength arguments: Keras requires non-negative floats
def _sanitize(value):
    if isinstance(value, (int, float, np.integer, np.floating)):
        return abs(float(value))
    return value

for _key in ('l1', 'l2'):
    if _key in data:
        data[_key] = _sanitize(data[_key])

tensorflow.keras.layers.ActivityRegularization(**data)