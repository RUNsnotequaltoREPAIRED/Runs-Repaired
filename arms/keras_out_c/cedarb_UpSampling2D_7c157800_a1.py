import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/7c157800c4ba73e560f80b34da65f9a64068e1f1.p', 'rb'))
# `size` removed (contained a non-positive value); the layer now uses the default size=(2, 2), so downstream tensors scale spatially by 2 instead of the original factors.
data.pop('size', None)
tensorflow.keras.layers.UpSampling2D(**data)