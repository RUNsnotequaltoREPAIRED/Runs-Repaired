import pickle
import ast
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/ec3c6f72721f345f5bac242b280b15a5eb9da80c.p', 'rb'))

while True:
    try:
        tensorflow.keras.layers.LSTM(**data)
        break
    except ValueError as e:
        msg = str(e)
        if 'Unrecognized keyword arguments' not in msg:
            raise
        start = msg.index('{')
        end = msg.rindex('}') + 1
        bad_keys = ast.literal_eval(msg[start:end])
        for k in bad_keys:
            data.pop(k, None)