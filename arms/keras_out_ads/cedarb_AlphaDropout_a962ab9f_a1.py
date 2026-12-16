import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/a962ab9f4e0b56ee6c76376186d950dcdc0aad21.p', 'rb'))

if 'rate' in data and data['rate'] is not None:
    data['rate'] = float(np.asarray(data['rate']).flatten()[0])

if 'seed' in data and data['seed'] is not None:
    seed_arr = np.asarray(data['seed'])
    if seed_arr.ndim == 0 or seed_arr.size == 1:
        data['seed'] = int(seed_arr.flatten()[0])
    else:
        data['seed'] = int(seed_arr.flatten()[0])

if 'noise_shape' in data and data['noise_shape'] is not None:
    data['noise_shape'] = tuple(np.asarray(data['noise_shape']).flatten().tolist())

tensorflow.keras.layers.AlphaDropout(**data)