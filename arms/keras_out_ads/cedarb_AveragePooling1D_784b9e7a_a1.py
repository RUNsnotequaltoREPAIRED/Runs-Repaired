import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling1D/784b9e7a716bcbeba5fc906f2a34391c5656e7c1.p', 'rb'))
if isinstance(data, dict):
    if 'pool_size' not in data or data['pool_size'] is None:
        data['pool_size'] = 2
tensorflow.keras.layers.AveragePooling1D(**data)