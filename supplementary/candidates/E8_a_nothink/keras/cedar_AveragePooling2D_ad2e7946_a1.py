import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling2D/ad2e79462982ccee63b51d2843180c28fc081838.p', 'rb'))
if 'pool_size' not in data or data.get('pool_size') is None:
    data['pool_size'] = (2, 2)
tensorflow.keras.layers.AveragePooling2D(**data)