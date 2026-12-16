import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/3af58dfbac457228c22b94147344760c906ae2bd.p', 'rb'))
# Removed invalid `size` (contained a non-positive upsampling factor); the layer now uses the default size=(2, 2, 2), so output spatial dims are upsampled 2x instead of the original (126, 56, ...) factors.
data.pop('size', None)
tensorflow.keras.layers.UpSampling3D(**data)