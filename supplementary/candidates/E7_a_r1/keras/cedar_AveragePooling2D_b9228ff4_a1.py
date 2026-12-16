import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling2D/b9228ff460018915deac1399ed7a6f1b201caeb5.p', 'rb'))
if not isinstance(data, dict):
    data = {}
if data.get('pool_size') is None:
    data['pool_size'] = (2, 2)
tensorflow.keras.layers.AveragePooling2D(**data)