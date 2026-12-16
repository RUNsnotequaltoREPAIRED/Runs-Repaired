import pickle
import numpy as np
import tensorflow as tf
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/c66e4d23d6b6b3f5bd2c6e4b4ad1ae79c9a206b0.p', 'rb'))
# Removed `seed` (non-integer ndarray): dropout is now seeded by global RNG state, so runs may no longer be reproducible.
data.pop('seed', None)
tf.keras.layers.AlphaDropout(**data)