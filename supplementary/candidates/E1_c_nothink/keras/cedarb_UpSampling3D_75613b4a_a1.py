import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/75613b4a075d2e9cd0530de286adca4e43b2ceb0.p', 'rb'))
del data['size']
# NOTE: removing `size` reverts to the default size=(2, 2, 2), changing upsampling factors along (dim1, dim2, dim3) for downstream users.
tensorflow.keras.layers.UpSampling3D(**data)