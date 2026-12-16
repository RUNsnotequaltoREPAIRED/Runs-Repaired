import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/7342420bacbd2a8b95d610d7b04026e672d8aa2e.p', 'rb'))

# Filter out unrecognized keyword arguments (e.g., 'causal') not supported by AdditiveAttention
valid_keys = {'use_scale', 'dropout', 'name'}
data = {k: v for k, v in data.items() if k in valid_keys}

tensorflow.keras.layers.AdditiveAttention(**data)