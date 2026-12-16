import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/852af9d8a1f92b26c50d502c49cfc2b89349e906.p', 'rb'))
data = {k: v for k, v in data.items() if k in ('use_scale', 'dropout')}
tensorflow.keras.layers.AdditiveAttention(**data)