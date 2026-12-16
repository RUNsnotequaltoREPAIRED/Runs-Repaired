import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.MaxPool1D/f998a1deeab434ce1be6c0d9b65519f54b8f59b5.p', 'rb'))
if 'pool_size' in data:
    data['pool_size'] = abs(data['pool_size'])
    if data['pool_size'] == 0:
        data['pool_size'] = 1
tensorflow.keras.layers.MaxPool1D(**data)