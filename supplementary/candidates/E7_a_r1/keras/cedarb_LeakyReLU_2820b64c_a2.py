import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/2820b64cd447cc08b1b5cccd923225e42dc2f967.p', 'rb'))

# Sanitize slope arguments: LeakyReLU requires a non-negative float
for key in ('alpha', 'negative_slope'):
    if key in data and data[key] is not None:
        val = float(data[key])
        if val < 0:
            val = abs(val)
        data[key] = val

tensorflow.keras.layers.LeakyReLU(**data)