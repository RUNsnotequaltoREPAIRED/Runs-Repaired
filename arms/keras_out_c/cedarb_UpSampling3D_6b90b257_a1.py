import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/6b90b257c044f4e5a6187587babfc5cceb71ef13.p', 'rb'))
# Removed `size` (contained an invalid negative value); the layer now uses the default size=(2, 2, 2), so output dims are upsampled 2x per axis instead of the original factors.
data.pop('size', None)
tensorflow.keras.layers.UpSampling3D(**data)