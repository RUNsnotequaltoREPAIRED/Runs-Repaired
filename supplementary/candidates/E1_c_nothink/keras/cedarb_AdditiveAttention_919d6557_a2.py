import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/919d65570dcacd495b5c3b9f8f63712a234ea06c.p', 'rb'))
# Removed 'causal' argument: AdditiveAttention does not accept a causal flag; causal masking must be handled via masks instead.
tensorflow.keras.layers.AdditiveAttention(**data)