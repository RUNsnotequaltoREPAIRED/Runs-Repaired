import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/79a3f69c1b073df0a16bdb47eb1b07c4e24cffaf.p', 'rb'))

data = dict(data)
for k, v in list(data.items()):
    if isinstance(v, np.ndarray):
        if v.size == 1:
            data[k] = v.item()
        else:
            data[k] = v.flatten()[0]

if 'rate' in data:
    rate = data['rate']
    if not (0 <= rate <= 1):
        data['rate'] = min(max(rate, 0.0), 1.0)

tensorflow.keras.layers.Dropout(**data)