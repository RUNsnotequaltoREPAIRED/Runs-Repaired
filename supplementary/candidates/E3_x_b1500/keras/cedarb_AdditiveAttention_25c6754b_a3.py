import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/25c6754b420f043b0df8f999541c0f7ee57bc8af.p', 'rb'))

valid_kwargs = {'use_scale', 'dropout'}
filtered_data = {k: v for k, v in data.items() if k in valid_kwargs}

tensorflow.keras.layers.AdditiveAttention(**filtered_data)