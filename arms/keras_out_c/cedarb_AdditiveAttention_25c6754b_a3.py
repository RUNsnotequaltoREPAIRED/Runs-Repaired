import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/25c6754b420f043b0df8f999541c0f7ee57bc8af.p', 'rb'))
# NOTE: 'causal' removed (unsupported by this AdditiveAttention version); causal masking semantics are dropped, downstream users must apply masking manually if required
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)