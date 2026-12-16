import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/7cafd50a278673643b26c99ed29197c38ae80cce.p', 'rb'))
# 'causal' removed: unsupported by AdditiveAttention in this Keras version; downstream users must apply causal masking externally to prevent attending to future timesteps
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)