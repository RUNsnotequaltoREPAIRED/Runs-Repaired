import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/8dcb7c5fc41866a9c03706706090d8e72a36f900.p', 'rb'))

rate = data.get('rate', 0.5)
if not isinstance(rate, (int, float, np.floating, np.integer)) or isinstance(rate, bool) or not (0.0 <= float(rate) <= 1.0):
    rate = 0.5
data['rate'] = float(rate)

for key in ('noise_shape', 'seed'):
    if key in data and data[key] is None:
        del data[key]

tensorflow.keras.layers.Dropout(**data)