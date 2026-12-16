import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/6b90b257c044f4e5a6187587babfc5cceb71ef13.p', 'rb'))
# Note: invalid `size` argument removed; UpSampling3D now uses the default size=(2, 2, 2), so output spatial dimensions are upsampled 2x per axis rather than by the original (18263, -23423, 1389) factors — downstream consumers must expect the new output shape.
data.pop('size', None)
tensorflow.keras.layers.UpSampling3D(**data)