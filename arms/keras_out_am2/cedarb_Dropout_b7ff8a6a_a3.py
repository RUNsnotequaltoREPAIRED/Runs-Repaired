import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/b7ff8a6ad2f9bfee461fb5a7b509dbcf3e529676.p', 'rb'))
if 'rate' in data:
    data['rate'] = min(max(float(data['rate']), 0.0), 0.99)
tensorflow.keras.layers.Dropout(**data)