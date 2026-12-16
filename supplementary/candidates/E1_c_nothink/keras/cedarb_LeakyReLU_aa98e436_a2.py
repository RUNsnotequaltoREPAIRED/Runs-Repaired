import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/aa98e4362e9d2e085169d39b1fb8c55d8b2cc9d6.p', 'rb'))
# Removing negative_slope: it was negative, which is invalid for LeakyReLU; default positive slope (0.3) is used instead.
data.pop('negative_slope', None)
tensorflow.keras.layers.LeakyReLU(**data)