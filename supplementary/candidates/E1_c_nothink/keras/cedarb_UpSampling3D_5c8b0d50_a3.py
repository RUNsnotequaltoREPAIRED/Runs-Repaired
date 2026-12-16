import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/5c8b0d5022b853d95c5d452cd9f14057a3faccd6.p', 'rb'))
# Removed invalid `size` (non-positive values); default size=(2, 2, 2) upsamples each spatial dim by 2
data.pop('size', None)
tensorflow.keras.layers.UpSampling3D(**data)