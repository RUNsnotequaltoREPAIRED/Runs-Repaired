import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a5ddc689419c9578ae64091e294e140853a095df.p', 'rb'))
if 'rate' in data and data['rate'] is not None:
    rate = data['rate']
    if isinstance(rate, np.ndarray):
        rate = float(rate.flatten()[0])
    elif isinstance(rate, (list, tuple)):
        rate = float(np.asarray(rate).flatten()[0])
    data['rate'] = rate
tensorflow.keras.layers.SpatialDropout1D(**data)