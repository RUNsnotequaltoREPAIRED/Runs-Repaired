import pickle
import numpy as np
import tensorflow
# Note: the `size` argument was removed because it contained invalid values; downstream users should be aware the layer now uses the default size=(2, 2, 2), changing output tensor spatial dimensions.
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/3af58dfbac457228c22b94147344760c906ae2bd.p', 'rb'))
data.pop('size', None)
tensorflow.keras.layers.UpSampling3D(**data)