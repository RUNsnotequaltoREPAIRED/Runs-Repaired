import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/013a7ce7b5aa1717151db7200266594f26f0b4e0.p', 'rb'))

# Sanitize the 'rate' argument: it must be a float between 0 and 1
if 'rate' in data:
    rate = data['rate']
    try:
        rate = float(rate)
        if not (0.0 <= rate <= 1.0):
            raise ValueError
    except (TypeError, ValueError):
        rate = 0.5
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)