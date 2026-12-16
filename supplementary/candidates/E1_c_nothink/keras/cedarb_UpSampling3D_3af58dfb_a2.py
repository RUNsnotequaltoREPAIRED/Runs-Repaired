import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/3af58dfbac457228c22b94147344760c906ae2bd.p', 'rb'))
# Removed `size` with invalid non-positive np.int8 values; default size=(2, 2, 2) now defines the upsampling layout.
data.pop('size', None)
tensorflow.keras.layers.UpSampling3D(**data)