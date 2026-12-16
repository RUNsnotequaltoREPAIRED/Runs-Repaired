import pickle
import inspect
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/ecf5d6f210142c67e25ebdbb867373f88da77641.p', 'rb'))

valid_params = set(inspect.signature(tensorflow.keras.layers.AdditiveAttention.__init__).parameters)
filtered_data = {k: v for k, v in data.items() if k in valid_params}
tensorflow.keras.layers.AdditiveAttention(**filtered_data)