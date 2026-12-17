import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/cf678ee92b1382719c49439bdc4ffc099c1456c8.p', 'rb'))
# causal removed: attention is now bidirectional; downstream users must apply causal masking manually if autoregressive behavior is needed
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)