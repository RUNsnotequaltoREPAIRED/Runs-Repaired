import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/ec02c74e85308ab49fe0c9fd8fc311bbd480ee6e.p', 'rb'))
data.pop('seed', None)
# Removed 'seed' argument; random seed is now nondeterministic for downstream reproducibility.
tensorflow.keras.layers.AlphaDropout(**data)