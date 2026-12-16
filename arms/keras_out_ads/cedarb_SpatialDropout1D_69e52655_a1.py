import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/69e52655bd026325b1cb01c004dfbd6cf0b5c400.p', 'rb'))

if isinstance(data, dict):
    rate = data.get('rate')
    if rate == [] or rate is None:
        data['rate'] = 0.0
    elif isinstance(rate, (list, tuple, np.ndarray)):
        if len(rate) == 1:
            data['rate'] = float(rate[0])
        else:
            data['rate'] = 0.0
    else:
        data['rate'] = float(rate)

tensorflow.keras.layers.SpatialDropout1D(**data)