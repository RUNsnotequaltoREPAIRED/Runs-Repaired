import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/aa98e4362e9d2e085169d39b1fb8c55d8b2cc9d6.p', 'rb'))
# 'negative_slope' removed (invalid negative value); layer now uses the default positive slope, so activation output semantics fall back to the standard LeakyReLU default for downstream layers.
data.pop('negative_slope', None)
tensorflow.keras.layers.LeakyReLU(**data)