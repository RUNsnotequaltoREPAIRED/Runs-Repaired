import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/6eb8dbc9531c138d6ca2d0a06249217e3a2e3c51.p', 'rb'))
if 'rate' in data and isinstance(data['rate'], np.ndarray):
    arr = np.asarray(data['rate']).flatten()
    valid = arr[(arr >= 0) & (arr <= 1)]
    data['rate'] = float(valid[0]) if valid.size > 0 else float(arr[0])
tensorflow.keras.layers.SpatialDropout1D(**data)