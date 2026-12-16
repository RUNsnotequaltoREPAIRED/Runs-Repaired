import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/fbd40ab088ba073bc07d3f0f9d1b83f12c6e709e.p', 'rb'))

for key in ('negative_slope', 'alpha'):
    if key in data and data[key] is not None and data[key] < 0:
        data[key] = abs(float(data[key]))

tensorflow.keras.layers.LeakyReLU(**data)