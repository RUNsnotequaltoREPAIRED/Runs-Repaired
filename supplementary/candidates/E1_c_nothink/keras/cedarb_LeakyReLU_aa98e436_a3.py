import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/aa98e4362e9d2e085169d39b1fb8c55d8b2cc9d6.p', 'rb'))
data.pop('negative_slope', None)
# Removed negative_slope so the layer uses its default positive slope; any caller relying on a custom negative slope value must supply it explicitly.
tensorflow.keras.layers.LeakyReLU(**data)