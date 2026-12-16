import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/b78ba1719fcdb3728b24c428462dfd4545289ae7.p', 'rb'))
# NOTE: 'causal' was removed (unsupported by this AdditiveAttention); downstream users must apply a causal/lower-triangular attention mask themselves to preserve no-future-timestep visibility.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)