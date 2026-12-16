import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/fbd40ab088ba073bc07d3f0f9d1b83f12c6e709e.p', 'rb'))
for key in ('alpha', 'negative_slope'):
    if key in data:
        value = data[key]
        if value is None:
            data[key] = 0.3
        else:
            value = float(value)
            data[key] = abs(value) if value != 0 else 0.3
tensorflow.keras.layers.LeakyReLU(**data)