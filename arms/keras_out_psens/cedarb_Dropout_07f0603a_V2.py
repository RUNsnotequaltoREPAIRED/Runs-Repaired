import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/07f0603af1d8a8d86816d0ff3fd096c3bdc8c813.p', 'rb'))
if 'rate' in data and data['rate'] is not None:
    rate = float(data['rate']) if np.isfinite(data['rate']) else 0.0
    data['rate'] = min(max(rate, 0.0), 1.0)
tensorflow.keras.layers.Dropout(**data)