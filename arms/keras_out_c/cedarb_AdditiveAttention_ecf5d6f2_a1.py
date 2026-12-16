import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/ecf5d6f210142c67e25ebdbb867373f88da77641.p', 'rb'))
# NOTE: 'causal' was removed (unsupported by AdditiveAttention); downstream users must apply causal (future-timestep) masking manually if that behavior is required.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)