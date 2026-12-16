import pickle
import numpy
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/5c8b0d5022b853d95c5d452cd9f14057a3faccd6.p', 'rb'))
# `data_format` was removed; the layer now uses its default 'channels_last' layout, so downstream input tensors must have shape (batch, dim1, dim2, dim3, channels)
tensorflow.keras.layers.UpSampling3D(**data)