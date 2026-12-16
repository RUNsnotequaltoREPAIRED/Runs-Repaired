import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/7342420bacbd2a8b95d610d7b04026e672d8aa2e.p', 'rb'))

valid_params = {'use_scale', 'dropout'}
data = {k: v for k, v in data.items() if k in valid_params}

tensorflow.keras.layers.AdditiveAttention(**data)