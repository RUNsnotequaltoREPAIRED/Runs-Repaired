import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling3D/9e8e4f1dcb301e768b879680882df3ded85eb0e7.p', 'rb'))

def sanitize(obj):
    if isinstance(obj, (np.integer,)):
        v = int(obj)
        return v if v > 0 else 1
    if isinstance(obj, (list, tuple)):
        return type(obj)(sanitize(x) for x in obj)
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    return obj

data = sanitize(data)

if 'strides' in data:
    s = data['strides']
    if not isinstance(s, (list, tuple)):
        s = (s, s, s)
    s = tuple(int(x) if int(x) > 0 else 1 for x in s)
    if len(s) != 3:
        s = (s[0],) * 3
    data['strides'] = s

if 'pool_size' in data:
    p = data['pool_size']
    if not isinstance(p, (list, tuple)):
        p = (p, p, p)
    p = tuple(int(x) if int(x) > 0 else 1 for x in p)
    if len(p) != 3:
        p = (p[0],) * 3
    data['pool_size'] = p

tensorflow.keras.layers.AveragePooling3D(**data)