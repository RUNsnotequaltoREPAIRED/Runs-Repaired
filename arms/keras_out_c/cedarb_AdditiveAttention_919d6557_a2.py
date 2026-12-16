import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/919d65570dcacd495b5c3b9f8f63712a234ea06c.p', 'rb'))
# Note: 'causal' removed (unsupported by AdditiveAttention); its truthy value implied causal (future) masking, which is no longer applied downstream.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)