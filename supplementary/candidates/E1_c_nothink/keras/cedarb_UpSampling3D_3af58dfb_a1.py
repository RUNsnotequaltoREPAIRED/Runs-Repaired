import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/3af58dfbac457228c22b94147344760c906ae2bd.p', 'rb'))
# Note: `data_format` may have been removed if present; removing `size` here would fall back to the default (2, 2, 2) upsampling factors, changing runtime scaling behavior for downstream users.
tensorflow.keras.layers.UpSampling3D(**data)