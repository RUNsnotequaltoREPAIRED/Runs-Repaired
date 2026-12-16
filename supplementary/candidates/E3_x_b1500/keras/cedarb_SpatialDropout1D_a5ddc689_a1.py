import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a5ddc689419c9578ae64091e294e140853a095df.p', 'rb'))

if 'rate' in data and np.ndim(data['rate']) > 0:
    rate = np.ravel(np.asarray(data['rate'], dtype=float))
    valid = rate[(rate >= 0) & (rate <= 1)]
    if valid.size > 0:
        data['rate'] = float(valid[0])
    else:
        data['rate'] = 0.5

tensorflow.keras.layers.SpatialDropout1D(**data)