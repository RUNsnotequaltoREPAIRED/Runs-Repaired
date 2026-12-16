import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/9012ac7e9cf9f4316e92a354bc8662302febd081.p', 'rb'))
# `size` removed: UpSampling3D now uses the default upsampling factors (2, 2, 2), so downstream layers will receive tensors with different (dim_1, dim_2, dim_3) spatial dimensions
data.pop('size', None)
tensorflow.keras.layers.UpSampling3D(**data)