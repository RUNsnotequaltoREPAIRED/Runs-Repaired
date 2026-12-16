import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/6b90b257c044f4e5a6187587babfc5cceb71ef13.p', 'rb'))
# Removed `size` argument; layer now uses default size=(2, 2, 2), which changes upsampling factors for downstream users.
data.pop('size', None)
tensorflow.keras.layers.UpSampling3D(**data)