import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/b6623f2e2d906a98564f215f950e236f79884495.p', 'rb'))
# Removed argument 'causal': Attention does not accept a causal flag; use causal masks via mask/use_causal_mask in call() if causal layout is needed.
del data['causal']
tensorflow.keras.layers.Attention(**data)