import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/472d1afeac5a3091b86b3c76e5a99bb5111c4d96.p', 'rb'))

# Sanitize slope arguments: LeakyReLU requires a non-negative float
for key in ('alpha', 'negative_slope'):
    if key in data:
        val = data[key]
        if val is None:
            data[key] = 0.3
        else:
            val = float(val)
            data[key] = abs(val) if val < 0 else val

tensorflow.keras.layers.LeakyReLU(**data)