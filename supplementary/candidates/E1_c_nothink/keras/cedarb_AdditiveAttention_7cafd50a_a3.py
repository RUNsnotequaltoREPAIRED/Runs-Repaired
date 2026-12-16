import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/7cafd50a278673643b26c99ed29197c38ae80cce.p', 'rb'))
# Removed 'causal' argument; if it was causal=True, masks are now non-causal (full attention over timesteps).
if 'causal' in data:
    del data['causal']
tensorflow.keras.layers.AdditiveAttention(**data)