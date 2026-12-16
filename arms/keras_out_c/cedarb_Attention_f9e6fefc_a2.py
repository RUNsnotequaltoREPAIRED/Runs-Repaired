import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/f9e6fefc556b64f5d1fc2bafebd6d44be776ff9f.p', 'rb'))
# 'causal' removed (unsupported by this Attention version): downstream users must not assume left-to-right causal masking and should supply an explicit mask if needed.
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)