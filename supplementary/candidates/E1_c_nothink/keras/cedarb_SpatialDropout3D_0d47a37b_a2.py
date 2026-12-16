import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/0d47a37b2cd950ab3d99c790ec9ef7fbcdf37ec7.p', 'rb'))
# NOTE: 'rate' was removed; the layer now uses the default dropout rate, which may alter regularization strength but not tensor layout.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout3D(**data)