import pickle
import numpy as np
import tensorflow as tf

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/27d870038fd3c5c3aa23f6cbddd4e221f57d2a82.p', 'rb'))

def sanitize(x):
    if isinstance(x, (np.ndarray, np.generic)):
        return x.item() if x.size == 1 else x.tolist()
    return x

data = {k: sanitize(v) for k, v in data.items()}
if 'rate' in data and isinstance(data['rate'], (list, tuple)):
    data['rate'] = float(data['rate'][0])

tf.keras.layers.SpatialDropout3D(**data)