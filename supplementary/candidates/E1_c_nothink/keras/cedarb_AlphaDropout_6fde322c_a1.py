import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/6fde322c2ad64f8f89f765ad6f1b10be802d3198.p', 'rb'))
data.pop('seed', None)
# The removed 'seed' argument only fixed RNG initialization; removing it lets Keras use its default random seed, which may change dropout masks across runs.
tensorflow.keras.layers.AlphaDropout(**data)