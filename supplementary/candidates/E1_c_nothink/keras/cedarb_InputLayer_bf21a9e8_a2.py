import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.InputLayer/bf21a9e8fbc5a3846fb05b4fa0859e0917b2202f.p', 'rb'))
# NOTE: 'input_shape' was removed; downstream code must not assume a specific input layout.
data.pop('input_shape', None)
tensorflow.keras.layers.InputLayer(**data)