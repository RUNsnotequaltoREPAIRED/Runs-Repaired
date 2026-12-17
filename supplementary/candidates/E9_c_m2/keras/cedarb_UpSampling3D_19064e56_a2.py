import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/19064e56e5fa5d81a9be98827126c8464061a737.p', 'rb'))
# Removed invalid `size` argument; default upsampling factor (2, 2, 2) is used, changing output spatial dimensions for downstream layers.
data.pop('size', None)
tensorflow.keras.layers.UpSampling3D(**data)