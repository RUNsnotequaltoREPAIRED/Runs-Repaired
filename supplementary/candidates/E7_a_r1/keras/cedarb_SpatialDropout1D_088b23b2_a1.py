import pickle
import numpy as np
import tensorflow

pickle_path = './tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/088b23b2e4aec1e1747b92f352623416638e376d.p'
data = pickle.load(open(pickle_path, 'rb'))

if 'rate' in data:
    try:
        rate = float(data['rate'])
    except (TypeError, ValueError):
        rate = 0.0
    if not (0.0 <= rate < 1.0):
        rate = min(max(rate, 0.0), 1.0 - 1e-7)
    data['rate'] = rate

tensorflow.keras.layers.SpatialDropout1D(**data)