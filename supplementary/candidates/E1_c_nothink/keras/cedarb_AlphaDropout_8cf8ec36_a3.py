import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/8cf8ec36add1a5d7eb5f60a671f9330cc41859c1.p', 'rb'))
# The removed argument 'seed' controlled random number generation reproducibility; downstream users should note output randomness is now non-deterministic without it.
data.pop('seed', None)
tensorflow.keras.layers.AlphaDropout(**data)