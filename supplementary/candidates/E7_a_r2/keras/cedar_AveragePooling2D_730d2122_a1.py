import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling2D/730d2122e1fa87d7620cec9c4e716f1fa7a2597d.p', 'rb'))
if 'pool_size' not in data or data.get('pool_size') is None:
    data['pool_size'] = (2, 2)
tensorflow.keras.layers.AveragePooling2D(**data)