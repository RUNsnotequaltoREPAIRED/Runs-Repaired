import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/73b4ac9d4f0f0db0932b7138aab0e94e33bc6472.p', 'rb'))

rate = data.get('rate')
try:
    rate_val = float(rate)
    valid = (0.0 <= rate_val <= 1.0) and not isinstance(rate, (list, tuple, dict, str, bool))
except (TypeError, ValueError):
    valid = False

if not valid:
    data['rate'] = 0.5

tensorflow.keras.layers.SpatialDropout1D(**data)