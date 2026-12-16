import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/b5998b3f8c15d97bb871aacb328a8985e17e083e.p', 'rb'))
# Removed invalid `size` (contained a non-positive value); the layer now defaults to size=(2, 2), changing the output spatial upsampling factors for downstream users.
data.pop('size', None)
tensorflow.keras.layers.UpSampling2D(**data)