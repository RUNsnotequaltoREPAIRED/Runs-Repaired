import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/dcb2da61b0dc29154127121915446469f0ff60c5.p', 'rb'))

def _sanitize(obj):
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_sanitize(v) for v in obj)
    if isinstance(obj, np.ndarray):
        return obj.item() if obj.size == 1 else obj
    if isinstance(obj, np.generic):
        return obj.item()
    return obj

data = _sanitize(data)

if 'rate' in data and isinstance(data['rate'], (list, tuple, np.ndarray)):
    data['rate'] = np.asarray(data['rate']).ravel()[0]

tensorflow.keras.layers.SpatialDropout1D(**data)