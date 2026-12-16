import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/41d1702da69f909ce8d3a4f1c0c1bf62e41fdcab.p', 'rb'))

if 'rate' in data and data['rate'] is not None:
    rate = np.asarray(data['rate'])
    if rate.ndim == 0:
        data['rate'] = float(rate)
    else:
        flat = rate.ravel()
        data['rate'] = float(flat[0]) if flat.size > 0 else 0.5

tensorflow.keras.layers.SpatialDropout2D(**data)