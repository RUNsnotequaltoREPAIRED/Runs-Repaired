import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/6b90b257c044f4e5a6187587babfc5cceb71ef13.p', 'rb'))

if 'size' in data:
    size = data['size']
    if isinstance(size, (tuple, list)):
        data['size'] = tuple(max(1, abs(int(s))) for s in size)
    else:
        data['size'] = max(1, abs(int(size)))

tensorflow.keras.layers.UpSampling3D(**data)