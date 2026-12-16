import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/68f8dfb6cea3781269e16b61db008eac02ed53e8.p', 'rb'))

if 'negative_slope' in data:
    ns = data['negative_slope']
    if ns is None or not isinstance(ns, (int, float, np.integer, np.floating)) or np.isnan(ns):
        data['negative_slope'] = 0.2
    elif float(ns) < 0:
        data['negative_slope'] = float(abs(ns))
    else:
        data['negative_slope'] = float(ns)

tensorflow.keras.layers.LeakyReLU(**data)