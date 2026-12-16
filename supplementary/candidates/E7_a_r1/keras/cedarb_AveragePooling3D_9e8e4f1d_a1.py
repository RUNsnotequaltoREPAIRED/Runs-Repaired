import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling3D/9e8e4f1dcb301e768b879680882df3ded85eb0e7.p', 'rb'))

if 'pool_size' not in data or data.get('pool_size') is None:
    data['pool_size'] = (2, 2, 2)

tensorflow.keras.layers.AveragePooling3D(**data)