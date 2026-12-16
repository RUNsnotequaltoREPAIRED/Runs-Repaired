import pickle
import numpy as np
import tensorflow
import inspect

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/7cafd50a278673643b26c99ed29197c38ae80cce.p', 'rb'))

valid_params = set(inspect.signature(tensorflow.keras.layers.AdditiveAttention.__init__).parameters) - {'self', 'args', 'kwargs'}
filtered_data = {k: v for k, v in data.items() if k in valid_params}

tensorflow.keras.layers.AdditiveAttention(**filtered_data)