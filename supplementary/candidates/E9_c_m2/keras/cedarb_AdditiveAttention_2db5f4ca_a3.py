import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/2db5f4cae7d780b238c7327a939fb8ea9fdfb9f1.p', 'rb'))
# causal removed: attention is now non-causal (bidirectional); downstream users must apply masking explicitly if causal behavior is needed.
if 'causal' in data:
    del data['causal']
tensorflow.keras.layers.AdditiveAttention(**data)