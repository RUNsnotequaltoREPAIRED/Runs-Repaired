import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/17ad44875d7698de26b874c3526d174e48067a35.p', 'rb'))

if not isinstance(data, dict):
    data = dict(data)

if 'rate' not in data:
    data['rate'] = 0.5

rate = data['rate']
if not isinstance(rate, (int, float, np.floating)) or not np.isfinite(rate) or rate < 0.0 or rate > 1.0:
    data['rate'] = 0.0

try:
    tensorflow.keras.layers.Dropout(**data)
except ValueError:
    data['rate'] = 0.0
    tensorflow.keras.layers.Dropout(**data)