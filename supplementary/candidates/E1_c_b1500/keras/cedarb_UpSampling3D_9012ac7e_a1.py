import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/9012ac7e9cf9f4316e92a354bc8662302febd081.p', 'rb'))
# `size` removed (contained invalid non-positive values); the layer now uses the default (2, 2, 2) upsampling factors, which changes the output tensor's spatial scaling for downstream users.
data.pop('size', None)
tensorflow.keras.layers.UpSampling3D(**data)