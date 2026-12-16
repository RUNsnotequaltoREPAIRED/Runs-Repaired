import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/8def51717971e4f9db84fd64c936ce79ccbf9967.p', 'rb'))

if 'rate' in data and isinstance(data['rate'], (np.ndarray, list, tuple)):
    arr = np.asarray(data['rate']).ravel()
    data['rate'] = float(arr[0]) if arr.size > 0 else 0.0
elif 'rate' in data and hasattr(data['rate'], 'item'):
    data['rate'] = float(data['rate'])

tensorflow.keras.layers.SpatialDropout1D(**data)