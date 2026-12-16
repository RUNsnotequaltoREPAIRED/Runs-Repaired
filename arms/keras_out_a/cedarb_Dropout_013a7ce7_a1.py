import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/013a7ce7b5aa1717151db7200266594f26f0b4e0.p', 'rb'))

if not isinstance(data, dict):
    data = {}

rate = data.get('rate')
if isinstance(rate, (list, tuple)):
    rate = rate[0] if len(rate) > 0 else None
if not isinstance(rate, (int, float, np.integer, np.floating)) or isinstance(rate, bool) or not (0.0 <= float(rate) <= 1.0):
    rate = 0.5
data['rate'] = float(rate)

tensorflow.keras.layers.Dropout(**data)