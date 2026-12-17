import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/5ff78b47d2e036bf16f62ad68b8d644f75f076a9.p', 'rb'))
# causal=True removed: AdditiveAttention no longer applies causal masking; downstream users must handle sequence ordering manually.
if 'causal' in data:
    del data['causal']
tensorflow.keras.layers.AdditiveAttention(**data)