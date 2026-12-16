import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/07f0603af1d8a8d86816d0ff3fd096c3bdc8c813.p', 'rb'))

if 'rate' in data:
    rate = data['rate']
    if hasattr(rate, 'item'):
        try:
            rate = rate.item()
        except Exception:
            pass
    try:
        rate = float(rate)
    except Exception:
        rate = 0.0
    if not (0.0 <= rate < 1.0):
        rate = 0.0
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)