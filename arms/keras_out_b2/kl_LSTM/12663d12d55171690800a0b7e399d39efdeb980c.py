import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/12663d12d55171690800a0b7e399d39efdeb980c.p', 'rb'))
data.pop('time_major', None)  # R-TM-POP (EAGLE rule-10 family): constructor-only test, batch-major layout documented
tensorflow.keras.layers.LSTM(**data)
