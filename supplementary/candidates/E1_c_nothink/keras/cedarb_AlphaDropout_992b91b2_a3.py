import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/992b91b299150a7495a9a6bd16647db33637dad4.p', 'rb'))
# NOTE: removed `seed` (array); without it, seeding is nondeterministic (no fixed RNG layout downstream)
data.pop('seed', None)
tensorflow.keras.layers.AlphaDropout(**data)