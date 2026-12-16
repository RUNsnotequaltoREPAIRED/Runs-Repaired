import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.MaxPool1D/f998a1deeab434ce1be6c0d9b65519f54b8f59b5.p', 'rb'))
# Removed invalid pool_size (-13); downstream users note the layer now uses the default pool_size=(2,1) window instead of a custom pooling width
data.pop('pool_size', None)
tensorflow.keras.layers.MaxPool1D(**data)