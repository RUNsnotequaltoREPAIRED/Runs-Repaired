import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/7c6c56e4060cecfb16e234f2a9b40fa2b43b48c7.p', 'rb'))

if 'rate' in data:
    try:
        rate = np.asarray(data['rate'], dtype=float).ravel()
        if rate.size == 0:
            data['rate'] = 0.5
        else:
            data['rate'] = float(np.clip(rate[0], 0.0, 1.0))
    except (TypeError, ValueError):
        data['rate'] = 0.5

tensorflow.keras.layers.Dropout(**data)