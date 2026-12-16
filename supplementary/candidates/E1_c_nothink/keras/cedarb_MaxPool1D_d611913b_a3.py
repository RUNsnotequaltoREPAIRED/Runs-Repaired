import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.MaxPool1D/d611913b8ded628484120029f07a0b83e7750c37.p', 'rb'))
# 'strides' was removed: it held a corrupted negative value that does not affect default pooling layout (defaults are applied downstream).
data.pop('strides', None)
tensorflow.keras.layers.MaxPool1D(**data)