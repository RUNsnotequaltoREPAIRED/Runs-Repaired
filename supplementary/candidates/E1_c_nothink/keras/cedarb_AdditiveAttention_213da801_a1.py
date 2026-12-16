import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/213da801bd3e0de94bdb04df0f92ee8d3f05bd70.p', 'rb'))
# 'causal' removed: unsupported by AdditiveAttention; no time-major layout change applies.
tensorflow.keras.layers.AdditiveAttention(**data)