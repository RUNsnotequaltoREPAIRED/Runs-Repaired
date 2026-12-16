import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/07f0603af1d8a8d86816d0ff3fd096c3bdc8c813.p', 'rb'))

if isinstance(data, dict):
    if 'rate' not in data:
        data['rate'] = 0.5
    tensorflow.keras.layers.Dropout(**data)
else:
    tensorflow.keras.layers.Dropout(*data)