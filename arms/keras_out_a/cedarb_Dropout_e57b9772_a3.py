import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/e57b97729b45490a72886f4000637dbef0e936b9.p', 'rb'))

# Ensure data is a dict of scalar keyword arguments
if not isinstance(data, dict):
    data = {'rate': data}

for key, value in data.items():
    if isinstance(value, np.ndarray):
        data[key] = value.flatten()[0].item()
    elif isinstance(value, (list, tuple)):
        data[key] = np.asarray(value).flatten()[0].item()

tensorflow.keras.layers.Dropout(**data)