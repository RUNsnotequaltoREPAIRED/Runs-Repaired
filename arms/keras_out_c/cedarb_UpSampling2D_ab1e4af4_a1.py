import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/ab1e4af4fa1b221dde3f26082a9037991d0f9c87.p', 'rb'))
# NOTE: removed invalid `size` (contained negative factors); the layer now defaults to size=(2, 2), so downstream feature maps will be 2x upscaled spatially.
data.pop('size', None)
tensorflow.keras.layers.UpSampling2D(**data)