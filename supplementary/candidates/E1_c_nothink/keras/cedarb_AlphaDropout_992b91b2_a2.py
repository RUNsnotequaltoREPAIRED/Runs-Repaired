import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/992b91b299150a7495a9a6bd16647db33637dad4.p', 'rb'))
# Removed `seed`: it was a non-integer array, causing ValueError in SeedGenerator; removal means dropout randomness is now non-reproducible (no fixed seed).
data.pop('seed', None)
tensorflow.keras.layers.AlphaDropout(**data)