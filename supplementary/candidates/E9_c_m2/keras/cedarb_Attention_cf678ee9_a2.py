import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/cf678ee92b1382719c49439bdc4ffc099c1456c8.p', 'rb'))
# causal=True was removed; downstream users must apply causal masking manually to preserve autoregressive attention semantics
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)