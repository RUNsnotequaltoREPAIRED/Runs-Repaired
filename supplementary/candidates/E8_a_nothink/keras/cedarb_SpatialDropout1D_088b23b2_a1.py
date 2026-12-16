import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/088b23b2e4aec1e1747b92f352623416638e376d.p', 'rb'))
if 'rate' in data:
    rate = data['rate']
    try:
        rate = float(rate)
    except (TypeError, ValueError):
        rate = 0.0
    if rate < 0.0 or rate > 1.0 or np.isnan(rate) or np.isinf(rate):
        rate = 0.0
    data['rate'] = rate
tensorflow.keras.layers.SpatialDropout1D(**data)