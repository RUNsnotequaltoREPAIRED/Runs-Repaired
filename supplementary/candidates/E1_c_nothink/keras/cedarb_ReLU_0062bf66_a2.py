import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ReLU/0062bf669adc3ecb1c084c726b19f71019298230.p', 'rb'))
# 'threshold' removed: an array-valued threshold is ambiguous in ReLU's internal comparisons (threshold < 0.0), so it must be a scalar for downstream use
if 'threshold' in data:
    del data['threshold']
tensorflow.keras.layers.ReLU(**data)