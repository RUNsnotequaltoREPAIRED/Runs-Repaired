import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/d9b1fc6998af6123a97f81988b05ef3dd27cf627.p', 'rb'))

# 'causal' removed (unsupported by AdditiveAttention in this version); downstream users: attention is now non-causal, i.e., it attends to all timesteps including future positions.
data.pop('causal', None)

tensorflow.keras.layers.AdditiveAttention(**data)