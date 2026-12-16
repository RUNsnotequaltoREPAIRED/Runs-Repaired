import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/1207febf707e45f966d69720434316e61edb893d.p', 'rb'))

# Filter out keyword arguments not supported by AdditiveAttention
valid_keys = {'use_scale', 'dropout'}
filtered_data = {k: v for k, v in data.items() if k in valid_keys}

tensorflow.keras.layers.AdditiveAttention(**filtered_data)