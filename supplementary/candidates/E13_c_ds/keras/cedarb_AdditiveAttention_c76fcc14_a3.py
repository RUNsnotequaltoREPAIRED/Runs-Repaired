import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/c76fcc14cd7abd358f59ce5f3d81b7c4d3400cfd.p', 'rb'))
data.pop('causal', None)  # causal removed: attention will not apply causal masking, so downstream queries can attend to future positions
tensorflow.keras.layers.AdditiveAttention(**data)