import pickle
import numpy as np
import tensorflow
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/7a14b35137a02e03f86f04a7d722661eb251d802.p', 'rb'))

def to_scalar(x):
    arr = np.asarray(x).reshape(-1)
    if arr.size == 0:
        return 0.5
    return float(arr[0])

if isinstance(data, dict):
    for k, v in list(data.items()):
        if k == 'rate':
            data[k] = to_scalar(v)
    data = {k: v for k, v in data.items() if k in ('rate', 'seed', 'name', 'trainable', 'dtype')}
else:
    data = {'rate': to_scalar(data)}

tensorflow.keras.layers.SpatialDropout1D(**data)