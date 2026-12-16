import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/0ecfc26882a23eb484e6ad1edb7285ba68116403.p', 'rb'))

if isinstance(data, dict):
    for key in ('negative_slope', 'alpha'):
        if key in data:
            value = data[key]
            try:
                value = float(value)
            except (TypeError, ValueError):
                value = 0.0
            if value < 0:
                value = 0.0
            data[key] = value

tensorflow.keras.layers.LeakyReLU(**data)