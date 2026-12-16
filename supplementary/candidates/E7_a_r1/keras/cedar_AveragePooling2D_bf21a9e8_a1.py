import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling2D/bf21a9e8fbc5a3846fb05b4fa0859e0917b2202f.p', 'rb'))
if data is None:
    data = {}
if 'pool_size' not in data:
    data['pool_size'] = (2, 2)
tensorflow.keras.layers.AveragePooling2D(**data)