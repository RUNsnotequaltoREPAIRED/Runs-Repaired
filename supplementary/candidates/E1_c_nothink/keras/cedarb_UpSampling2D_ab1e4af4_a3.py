import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/ab1e4af4fa1b221dde3f26082a9037991d0f9c87.p', 'rb'))
data.pop('size', None)
# `size` removed: original invalid upsampling factors were non-positive; default size=(2, 2) restores standard 2x upsampling in both spatial dimensions.
tensorflow.keras.layers.UpSampling2D(**data)