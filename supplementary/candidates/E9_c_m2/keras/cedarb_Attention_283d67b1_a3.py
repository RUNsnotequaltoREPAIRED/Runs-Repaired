import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/283d67b1b6d6d369313094d8831f8397799006bb.p', 'rb'))
# causal removed: without causal masking, attention will attend to all positions including future tokens
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)