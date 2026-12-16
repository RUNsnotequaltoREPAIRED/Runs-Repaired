import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/0aeebc6229a3f93438439f8d5219fe2611174d70.p', 'rb'))

if isinstance(data, dict) and 'rate' in data:
    rate = data['rate']
    if isinstance(rate, np.ndarray):
        flat = np.asarray(rate).reshape(-1)
        data['rate'] = float(flat[0]) if flat.size > 0 else 0.0
    elif isinstance(rate, (list, tuple)):
        data['rate'] = float(rate[0]) if len(rate) > 0 else 0.0
    else:
        data['rate'] = float(rate)

tensorflow.keras.layers.SpatialDropout1D(**data)