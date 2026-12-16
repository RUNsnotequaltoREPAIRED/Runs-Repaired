import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/6b90b257c044f4e5a6187587babfc5cceb71ef13.p', 'rb'))
# Removed invalid `size` (contained negative factor); layer now uses default size=(2, 2, 2), so each spatial dim is upsampled 2x instead of custom factors.
data.pop('size', None)
tensorflow.keras.layers.UpSampling3D(**data)