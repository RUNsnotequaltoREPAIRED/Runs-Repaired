import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/79a3685230b751a9df7b769569c685fc70c415de.p', 'rb'))
if 'rate' in data:
    rate = float(data['rate'])
    if not (np.isfinite(rate) and 0.0 <= rate <= 1.0):
        rate = 0.5
    data['rate'] = rate
tensorflow.keras.layers.Dropout(**data)