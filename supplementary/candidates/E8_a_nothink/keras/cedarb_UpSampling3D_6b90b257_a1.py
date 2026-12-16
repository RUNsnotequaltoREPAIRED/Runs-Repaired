import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/6b90b257c044f4e5a6187587babfc5cceb71ef13.p', 'rb'))
if 'size' in data and data['size'] is not None:
    data['size'] = tuple(int(s) if s > 0 else 1 for s in np.atleast_1d(data['size']))
tensorflow.keras.layers.UpSampling3D(**data)