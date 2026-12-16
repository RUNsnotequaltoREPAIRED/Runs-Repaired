import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/07f0603af1d8a8d86816d0ff3fd096c3bdc8c813.p', 'rb'))
# `rate` removed: invalid non-float value (out of [0, 1]); dropout rate now defaults to 0.0 (no dropout applied)
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)