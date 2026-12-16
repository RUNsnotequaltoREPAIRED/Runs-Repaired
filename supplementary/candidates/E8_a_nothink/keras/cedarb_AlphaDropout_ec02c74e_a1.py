import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/ec02c74e85308ab49fe0c9fd8fc311bbd480ee6e.p', 'rb'))
try:
    tensorflow.keras.layers.AlphaDropout(**data)
except TypeError:
    data = {k: v for k, v in data.items()}
    tensorflow.keras.layers.AlphaDropout(**data)