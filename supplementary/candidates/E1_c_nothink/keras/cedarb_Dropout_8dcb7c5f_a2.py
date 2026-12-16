import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/8dcb7c5fc41866a9c03706706090d8e72a36f900.p', 'rb'))
# Note: removing `rate` means the layer uses the library default rate; any downstream tensor layout/dropout behavior assumptions tied to the removed rate no longer hold.
data = {k: v for k, v in data.items() if k != 'rate'}
tensorflow.keras.layers.Dropout(**data)