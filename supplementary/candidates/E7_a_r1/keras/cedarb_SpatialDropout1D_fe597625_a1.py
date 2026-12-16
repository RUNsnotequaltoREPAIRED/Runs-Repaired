import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/fe5976253360d6aa4cf642f1efa9136ac0b551f7.p', 'rb'))

# Sanitize the 'rate' argument so it is a valid float in [0, 1)
if 'rate' in data:
    try:
        rate = float(data['rate'])
    except (TypeError, ValueError):
        rate = 0.5
    if np.isnan(rate) or np.isinf(rate):
        rate = 0.5
    else:
        rate = min(max(rate, 0.0), 0.99)
    data['rate'] = rate

tensorflow.keras.layers.SpatialDropout1D(**data)