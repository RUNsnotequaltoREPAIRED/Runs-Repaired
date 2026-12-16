import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/ab1e4af4fa1b221dde3f26082a9037991d0f9c87.p', 'rb'))
# Layout note: the invalid `size` argument was removed, so UpSampling2D falls back to the default size=(2, 2), changing the output spatial dimensions relative to the originally requested upsampling factors.
data.pop('size', None)
tensorflow.keras.layers.UpSampling2D(**data)