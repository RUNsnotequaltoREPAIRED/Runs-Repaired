import pickle
import numpy as np
import tensorflow

with open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/0961b4b67c4f6069b13af031dbb73dcc33bd8dff.p', 'rb') as f:
    data = pickle.load(f)

tensorflow.keras.layers.SpatialDropout1D(**data)