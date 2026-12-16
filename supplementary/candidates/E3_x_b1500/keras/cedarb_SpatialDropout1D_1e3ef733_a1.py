import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/1e3ef7338dba8022cc828c18c2cf042ba3b94ddd.p', 'rb'))

if 'rate' in data and data['rate'] is not None:
    rate = data['rate']
    if np.ndim(rate) > 0:
        rate = float(np.asarray(rate).ravel()[0])
    else:
        rate = float(rate)
    data['rate'] = min(max(rate, 0.0), 1.0)

tensorflow.keras.layers.SpatialDropout1D(**data)