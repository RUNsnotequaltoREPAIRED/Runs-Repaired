import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/5345d4d8941161120d73b812f26abb67c54e13ea.p', 'rb'))
# 'causal' removed: Attention has no causal argument; causal masking must be applied downstream (e.g., via masks), layout unchanged.
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)