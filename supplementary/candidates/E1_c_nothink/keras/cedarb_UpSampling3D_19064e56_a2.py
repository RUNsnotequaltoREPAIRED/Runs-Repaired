import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/19064e56e5fa5d81a9be98827126c8464061a737.p', 'rb'))
# Removing 'size' argument: invalid non-positive values would corrupt the output spatial layout; default size=(2, 2, 2) applies.
data.pop('size', None)
tensorflow.keras.layers.UpSampling3D(**data)