import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/1207febf707e45f966d69720434316e61edb893d.p', 'rb'))
data.pop('causal', None)
# Note: 'causal' argument removed; AdditiveAttention does not support causal masking, so no causal layout semantics are applied downstream.
tensorflow.keras.layers.AdditiveAttention(**data)