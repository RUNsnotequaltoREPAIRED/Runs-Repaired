import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/1064afe3d2d2a061bcbd41ce5dd4ca7f72a8d82a.p', 'rb'))
# 'seed' removed: AlphaDropout does not accept a seed argument; reproducibility must be handled via global tf.random seeding.
data.pop('seed', None)
tensorflow.keras.layers.AlphaDropout(**data)