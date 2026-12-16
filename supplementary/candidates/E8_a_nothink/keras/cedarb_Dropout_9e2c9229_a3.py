import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/9e2c92295028b2b404fd5c2779d723a7a409284f.p', 'rb'))

if 'rate' in data and isinstance(data['rate'], (np.ndarray, list, tuple)):
    arr = np.asarray(data['rate']).ravel()
    if arr.size == 1:
        data['rate'] = float(arr[0])
    else:
        for v in arr:
            d = dict(data)
            d['rate'] = float(v)
            tensorflow.keras.layers.Dropout(**d)
        raise SystemExit(0)

tensorflow.keras.layers.Dropout(**data)