import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/6b90b257c044f4e5a6187587babfc5cceb71ef13.p', 'rb'))

if 'size' in data and data['size'] is not None:
    size = data['size']
    if isinstance(size, (int, np.integer)):
        size = (abs(int(size)) or 1,) * 3
    else:
        size = tuple(abs(int(v)) or 1 for v in size)
    data['size'] = size

tensorflow.keras.layers.UpSampling3D(**data)