import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/77a134044a12ecb9bd9b78dcfd0e936b92a5579e.p', 'rb'))
# Removed causal flag: downstream users must apply causal masking manually via use_causal_mask at call time
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)