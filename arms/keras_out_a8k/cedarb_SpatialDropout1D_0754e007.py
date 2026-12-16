import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/0754e0070bc3448c914813a010a5fcd3d1edca82.p', 'rb'))

rate = data.get('rate')
if rate is not None and not np.isscalar(rate):
    arr = np.asarray(rate, dtype=float).ravel()
    if arr.size > 0:
        data['rate'] = float(np.clip(arr[0], 0.0, 1.0))

tensorflow.keras.layers.SpatialDropout1D(**data)