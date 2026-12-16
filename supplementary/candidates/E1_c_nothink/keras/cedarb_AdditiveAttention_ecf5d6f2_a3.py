import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/ecf5d6f210142c67e25ebdbb867373f88da77641.p', 'rb'))
# Removed 'causal' argument; AdditiveAttention does not accept it, masking/causal behavior must be handled downstream.
if 'causal' in data:
    del data['causal']
tensorflow.keras.layers.AdditiveAttention(**data)