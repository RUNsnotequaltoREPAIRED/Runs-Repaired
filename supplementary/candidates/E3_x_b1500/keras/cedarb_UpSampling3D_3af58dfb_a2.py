import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/3af58dfbac457228c22b94147344760c906ae2bd.p', 'rb'))

if 'size' in data and data['size'] is not None:
    size = data['size']
    if isinstance(size, (tuple, list)):
        data['size'] = tuple(max(int(abs(v)), 1) for v in size)
    else:
        data['size'] = max(int(abs(size)), 1)

tensorflow.keras.layers.UpSampling3D(**data)