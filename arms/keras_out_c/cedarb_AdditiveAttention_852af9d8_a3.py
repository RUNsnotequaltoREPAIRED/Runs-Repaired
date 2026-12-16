import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/852af9d8a1f92b26c50d502c49cfc2b89349e906.p', 'rb'))
# NOTE: 'causal' removed (unsupported by AdditiveAttention); no causal/look-ahead masking is applied at runtime — downstream users must supply an explicit mask to preserve causality.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)