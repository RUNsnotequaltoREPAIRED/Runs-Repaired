import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/c76fcc14cd7abd358f59ce5f3d81b7c4d3400cfd.p', 'rb'))
# Removed 'causal': causal masking is not supported by AdditiveAttention in this Keras version; downstream users must apply causal masks manually if needed.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)