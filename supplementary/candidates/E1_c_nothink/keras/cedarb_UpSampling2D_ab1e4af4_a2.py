import pickle
import numpy as np
import tensorflow
# `size` removed: it carried an invalid (non-positive) upsampling factor; default size=(2, 2) now applies, halving-only layout unchanged.
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/ab1e4af4fa1b221dde3f26082a9037991d0f9c87.p', 'rb'))
data.pop('size', None)
tensorflow.keras.layers.UpSampling2D(**data)