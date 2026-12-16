import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/d9b1fc6998af6123a97f81988b05ef3dd27cf627.p', 'rb'))
data.pop('causal', None)
# Removing 'causal': masked/unidirectional causality is not supported by AdditiveAttention; downstream users must apply a causal mask manually.
tensorflow.keras.layers.AdditiveAttention(**data)