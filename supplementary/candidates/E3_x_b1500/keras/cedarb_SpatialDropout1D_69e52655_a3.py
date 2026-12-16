import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/69e52655bd026325b1cb01c004dfbd6cf0b5c400.p', 'rb'))

if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (list, tuple, np.ndarray)):
        rate = float(rate[0]) if len(rate) > 0 else 0.5
    elif isinstance(rate, (int, float, np.integer, np.floating)):
        rate = float(rate)
    else:
        rate = 0.5
    if not (0.0 <= rate < 1.0):
        rate = 0.5
    data['rate'] = rate
else:
    data['rate