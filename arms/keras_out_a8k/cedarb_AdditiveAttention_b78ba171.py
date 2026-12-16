import pickle
import numpy as np
import tensorflow
import inspect

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/b78ba1719fcdb3728b24c428462dfd4545289ae7.p', 'rb'))

valid_params = inspect.signature(tensorflow.keras.layers.AdditiveAttention.__init__).parameters
filtered_data = {k: v for k, v in data.items() if k in valid_params}

tensorflow.keras.layers.AdditiveAttention(**filtered_data)