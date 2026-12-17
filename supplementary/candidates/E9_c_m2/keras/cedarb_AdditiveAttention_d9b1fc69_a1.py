import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/d9b1fc6998af6123a97f81988b05ef3dd27cf627.p', 'rb'))
# Removed causal argument; downstream users must apply causal masking manually since AdditiveAttention does not support causal masking
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)