import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling2D/00d3977e5bf51f05999588351f6d10ec7857edeb.p', 'rb'))

if data.get('pool_size') is not None:
    ps = data['pool_size']
    if isinstance(ps, (int, np.integer)):
        ps = [int(ps)]
    else:
        ps = [int(v) for v in ps]
    ps = [v if v > 0 else 1 for v in ps]
    if len(ps) == 1:
        ps = [ps[0], ps[0]]
    data['pool_size'] = tuple(ps)

if data.get('strides') is not None:
    st = data['strides']
    if isinstance(st, (int, np.integer)):
        st = [int(st)]
    else:
        st = [int(v) for v in st]
    st = [v if v > 0 else 1 for v in st]
    if len(st) == 1:
        st = [st[0], st[0]]
    data['strides'] = tuple(st)

tensorflow.keras.layers.AveragePooling2D(**data)