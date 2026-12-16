import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/6171fa79fac9b78b1035c718ce9ff9e5985658b3.p', 'rb'))
# Removed 'causal': it is not accepted by AdditiveAttention and did not change runtime layout semantics
tensorflow.keras.layers.AdditiveAttention(**data)