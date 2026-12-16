import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/6171fa79fac9b78b1035c718ce9ff9e5985658b3.p', 'rb'))
valid_params = {'use_scale', 'dropout'}
filtered_data = {k: v for k, v in data.items() if k in valid_params}
tensorflow.keras.layers.AdditiveAttention(**filtered_data)