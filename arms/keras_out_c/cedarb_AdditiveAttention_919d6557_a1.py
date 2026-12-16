import pickle
import numpy as np
import tensorflow
# NOTE: 'causal' was removed (unsupported by AdditiveAttention); causal masking is not applied and must be supplied downstream via an explicit mask.
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/919d65570dcacd495b5c3b9f8f63712a234ea06c.p', 'rb'))
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)