import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/b1181608454321c6dc93a1fd451cdffa97c51a3b.p', 'rb'))
# Removed 'causal' argument: Attention does not support causal masking; downstream users must apply a causal mask manually if needed.
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)