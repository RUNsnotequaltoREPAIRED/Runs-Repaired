import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/a5a0e8cde02a50c312e63fe8611ace8573e55001.p', 'rb'))
# 'causal' removed: unsupported by tf.keras.layers.Attention; causal masking must be handled via masks/use_causal_mask in the call
del data['causal']
tensorflow.keras.layers.Attention(**data)