import pickle
import numpy as np
import tensorflow

path = 'tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/6b90b257c044f4e5a6187587babfc5cceb71ef13.p'
data = pickle.load(open(path, 'rb'))

if 'size' in data and data['size'] is not None:
    size = data['size']
    if isinstance(size, (tuple, list)):
        size = tuple(int(max(1, abs(int(v)))) for v in size)
    else:
        size = int(max(1, abs(int(size))))
    data['size'] = size

tensorflow.keras.layers.UpSampling3D(**data)