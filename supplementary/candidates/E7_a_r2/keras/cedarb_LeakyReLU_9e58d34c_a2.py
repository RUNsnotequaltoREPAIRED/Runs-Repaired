import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/9e58d34cf19486fba66d6529fe2b00d4b8c836ec.p', 'rb'))

slope_keys = ('negative_slope', 'alpha')
for key in slope_keys:
    if key in data:
        value = data[key]
        if value is None:
            data[key] = 0.3
        else:
            try:
                value = float(value)
            except (TypeError, ValueError):
                value = 0.3
            if not np.isfinite(value):
                value = 0.3
            elif value < 0:
                value = abs(value)
            data[key] = value

tensorflow.keras.layers.LeakyReLU(**data)