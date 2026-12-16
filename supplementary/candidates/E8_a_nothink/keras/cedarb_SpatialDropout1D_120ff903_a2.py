import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/120ff903b80797df9e11d28eee2abbd81dab4a54.p', 'rb'))

# Sanitize invalid rate values
if 'rate' in data:
    rate = float(data['rate'])
    if not (0.0 <= rate < 1.0):
        rate = 0.5
    data['rate'] = rate

tensorflow.keras.layers.SpatialDropout1D(**data)