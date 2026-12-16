import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/4122c8d35bfbe5fb06e1552adf4dec136f690931.p', 'rb'))
valid_kwargs = {k: v for k, v in data.items() if k in ('use_scale', 'dropout')}
tensorflow.keras.layers.AdditiveAttention(**valid_kwargs)