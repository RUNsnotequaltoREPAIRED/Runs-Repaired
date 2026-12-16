import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/f0af127715bc158611d45bd800e7dea3b13d7303.p', 'rb'))
# Removed `seed` argument: it was a non-integer array; downstream users must supply an integer seed (or omit it) to control reproducibility.
tensorflow.keras.layers.AlphaDropout(**data)