import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/919d65570dcacd495b5c3b9f8f63712a234ea06c.p', 'rb'))

valid_keys = {'use_scale', 'dropout'}
filtered_data = {k: v for k, v in data.items() if k in valid_keys}

tensorflow.keras.layers.AdditiveAttention(**filtered_data)