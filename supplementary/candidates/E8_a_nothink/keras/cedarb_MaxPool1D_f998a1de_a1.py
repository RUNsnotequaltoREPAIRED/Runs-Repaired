import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.MaxPool1D/f998a1deeab434ce1be6c0d9b65519f54b8f59b5.p', 'rb'))
data = {k: v for k, v in data.items() if v is not None}
if 'pool_size' in data and isinstance(data['pool_size'], (int, np.integer)) and int(data['pool_size']) <= 0:
    data['pool_size'] = 1
tensorflow.keras.layers.MaxPool1D(**data)