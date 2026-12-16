import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/9f617a0b47dde941946504093804d19d2d34f802.p', 'rb'))

if isinstance(data, dict):
    rate = data.get('rate', 0.0)
    try:
        rate = float(rate)
    except (TypeError, ValueError):
        rate = 0.0
    if not 0.0 <= rate <= 1.0:
        rate = 0.0
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)