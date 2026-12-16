import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/2820b64cd447cc08b1b5cccd923225e42dc2f967.p', 'rb'))

# Sanitize LeakyReLU slope arguments: value must be a non-negative float
for key in ('alpha', 'negative_slope'):
    if key in data and data[key] is not None:
        val = float(data[key])
        data[key] = abs(val)

tensorflow.keras.layers.LeakyReLU(**data)