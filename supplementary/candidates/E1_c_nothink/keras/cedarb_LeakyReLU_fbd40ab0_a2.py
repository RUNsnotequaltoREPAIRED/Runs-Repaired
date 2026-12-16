import pickle
import numpy as np
import tensorflow
# 'negative_slope' was removed: it was a negative value, which is invalid for LeakyReLU; the layer now uses the default slope of 0.3 for negative inputs.
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/fbd40ab088ba073bc07d3f0f9d1b83f12c6e709e.p', 'rb'))
data.pop('negative_slope', None)
tensorflow.keras.layers.LeakyReLU(**data)