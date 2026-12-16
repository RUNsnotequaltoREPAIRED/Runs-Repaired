import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/ceb00b9fe51fc4e09a0b84093a0e8f0f01618366.p', 'rb'))
if 'rate' in data and isinstance(data['rate'], np.ndarray):
    rate_val = data['rate'].flatten()[0]
    data['rate'] = float(rate_val)
for k, v in data.items():
    if isinstance(v, np.ndarray) and v.size == 1:
        data[k] = v.item()
tensorflow.keras.layers.Dropout(**data)