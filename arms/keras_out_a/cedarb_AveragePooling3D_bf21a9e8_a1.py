import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling3D/bf21a9e8fbc5a3846fb05b4fa0859e0917b2202f.p', 'rb'))
if 'pool_size' not in data or data['pool_size'] is None:
    data['pool_size'] = (2, 2, 2)
tensorflow.keras.layers.AveragePooling3D(**data)