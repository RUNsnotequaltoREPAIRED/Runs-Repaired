import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/852af9d8a1f92b26c50d502c49cfc2b89349e906.p', 'rb'))
# Removed causal flag: AdditiveAttention no longer applies a causal mask, so future timesteps are not hidden during attention.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)