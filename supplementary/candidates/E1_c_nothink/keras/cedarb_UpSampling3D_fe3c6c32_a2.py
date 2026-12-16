import pickle
import numpy
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/fe3c6c32f54e7dea637dfd12190ac5c10bd6fdae.p', 'rb'))
data.pop('size', None)
import tensorflow
# The invalid `size` argument was removed; UpSampling3D will default to (2, 2, 2) upsampling, which changes output spatial dimensions accordingly for downstream layers.
tensorflow.keras.layers.UpSampling3D(**data)