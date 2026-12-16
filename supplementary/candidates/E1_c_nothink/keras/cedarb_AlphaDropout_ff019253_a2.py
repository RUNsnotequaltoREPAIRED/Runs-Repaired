import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/ff0192533cc6dd005bde4ff8453a2a7f58387384.p', 'rb'))
# Removed 'seed' argument: it does not affect runtime output layout, only RNG seeding.
data.pop('seed', None)
tensorflow.keras.layers.AlphaDropout(**data)