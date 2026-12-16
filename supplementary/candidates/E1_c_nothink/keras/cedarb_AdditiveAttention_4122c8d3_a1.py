import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/4122c8d35bfbe5fb06e1552adf4dec136f690931.p', 'rb'))
data.pop('causal', None)
# Removed 'causal' argument: AdditiveAttention does not support causal masking here; apply causal masking manually downstream if needed.
tensorflow.keras.layers.AdditiveAttention(**data)