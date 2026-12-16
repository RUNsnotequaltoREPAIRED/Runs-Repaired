import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/b78ba1719fcdb3728b24c428462dfd4545289ae7.p', 'rb'))
data = {k: v for k, v in data.items() if k in ('use_scale', 'dropout')}
tensorflow.keras.layers.AdditiveAttention(**data)