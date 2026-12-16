import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/cf678ee92b1382719c49439bdc4ffc099c1456c8.p', 'rb'))
data.pop('causal', None)
# 'causal' was removed: its value implied masked (causal) attention semantics; downstream users must apply causal masking manually via the mask argument if needed.
tensorflow.keras.layers.Attention(**data)