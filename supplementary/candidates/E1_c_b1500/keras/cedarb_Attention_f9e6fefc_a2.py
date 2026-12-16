import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/f9e6fefc556b64f5d1fc2bafebd6d44be776ff9f.p', 'rb'))
# 'causal' removed: the layer now computes full (non-causal) attention, so outputs may attend to future timesteps.
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)