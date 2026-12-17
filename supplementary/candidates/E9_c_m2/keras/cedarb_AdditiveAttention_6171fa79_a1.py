import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/6171fa79fac9b78b1035c718ce9ff9e5985658b3.p', 'rb'))
# causal removed: AdditiveAttention does not support causal masking; downstream users must supply a causal mask via attention_mask to preserve autoregressive layout semantics.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)