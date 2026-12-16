import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/73b4ac9d4f0f0db0932b7138aab0e94e33bc6472.p', 'rb'))

# Sanitize the 'rate' argument: must be a float between 0 and 1
if 'rate' in data:
    try:
        rate = float(data['rate'])
        if not (0.0 <= rate <= 1.0):
            rate = 0.5
    except (TypeError, ValueError):
        rate = 0.5
    data['rate'] = rate

tensorflow.keras.layers.SpatialDropout1D(**data)