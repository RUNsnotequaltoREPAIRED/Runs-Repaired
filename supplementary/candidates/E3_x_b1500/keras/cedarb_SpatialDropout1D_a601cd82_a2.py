import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a601cd82ddf6b076da22c4dccb613c213afce6c7.p', 'rb'))

if isinstance(data, dict) and 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (list, tuple, np.ndarray)):
        rate = float(np.ravel(rate)[0]) if np.size(rate) else 0.5
    else:
        rate = float(rate)
    if rate < 0.0 or rate > 1.0:
        rate = 0.5
    data['rate'] = rate

tensorflow.keras.layers.SpatialDropout1D(**data)