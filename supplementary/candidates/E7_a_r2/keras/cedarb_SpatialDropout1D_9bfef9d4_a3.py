import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/9bfef9d4e8cfd8580e712aaf71f54bc5b6f57c3c.p', 'rb'))

if 'rate' in data and data['rate'] is not None:
    rate = data['rate']
    if isinstance(rate, np.ndarray):
        rate = float(np.asarray(rate).flatten()[0])
    elif isinstance(rate, (list, tuple)):
        rate = float(rate[0])
    data['rate'] = rate

tensorflow.keras.layers.SpatialDropout1D(**data)