import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/fe3c6c32f54e7dea637dfd12190ac5c10bd6fdae.p', 'rb'))
# Removed invalid `size` argument; output spatial dimensions now use default upsampling factors (2, 2, 2) instead of the specified values.
data.pop('size', None)
tensorflow.keras.layers.UpSampling3D(**data)