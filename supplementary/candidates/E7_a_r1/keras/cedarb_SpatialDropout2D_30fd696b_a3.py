import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/30fd696bdcda9f3a198c56a45624bdc8916bf0e6.p', 'rb'))

if 'rate' in data and data['rate'] is not None:
    rate = data['rate']
    if isinstance(rate, (list, tuple, np.ndarray)):
        arr = np.asarray(rate, dtype=float).ravel()
        rate = float(arr[0]) if arr.size > 0 else 0.5
    else:
        rate = float(rate)
    rate = min(max(rate, 0.0), 1.0)
    data['rate'] = rate

tensorflow.keras.layers.SpatialDropout2D(**data)