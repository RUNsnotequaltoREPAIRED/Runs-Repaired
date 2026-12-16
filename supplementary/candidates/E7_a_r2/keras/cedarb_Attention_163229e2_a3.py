import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/163229e2c3e3c652f59a06edbc6821e3e940f581.p', 'rb'))

valid_kwargs = {'use_scale', 'score_mode'}
filtered_data = {k: v for k, v in data.items() if k in valid_kwargs}

tensorflow.keras.layers.Attention(**filtered_data)