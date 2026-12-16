import pickle
import numpy as np
import tensorflow

with open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/7fb5985f23a2f3a665040c7ec888e4b418169c9c.p', 'rb') as f:
    data = pickle.load(f)

if 'rate' not in data:
    data['rate'] = 0.5

tensorflow.keras.layers.SpatialDropout1D(**data)